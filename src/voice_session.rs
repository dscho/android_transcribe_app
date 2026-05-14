use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{Receiver, Sender};
use jni::objects::{GlobalRef, JObject};
use jni::JNIEnv;
use transcribe_rs::TranscriptionEngine;

use crate::engine;

pub struct SendStream(#[allow(dead_code)] pub cpal::Stream);
unsafe impl Send for SendStream {}
unsafe impl Sync for SendStream {}

/// Re-transcribe the full accumulated audio every 2 s of new audio. The
/// worker reads `audio_buffer` directly and runs the model on the entire
/// utterance-so-far, replacing the previously-displayed hypothesis with
/// the latest one. No stable/tail split: the model has consistent
/// acoustic context across re-transcriptions, so words near the end of
/// speech do not get dropped when later context arrives. CPU cost scales
/// linearly with utterance length; on a flagship phone with int8
/// Parakeet this is comfortably real-time for typical dictation lengths.
/// The Java side renders each update via `setComposingText`, finalising
/// on end-of-utterance with `finishComposingText` + trailing space.
const UPDATE_INTERVAL_SAMPLES: u64 = 32_000;

enum WorkerMsg {
    ProcessNow,
    EndOfUtterance,
}

pub struct StreamState {
    worker_tx: Sender<WorkerMsg>,
    active: Arc<AtomicBool>,
    /// Number of samples we'd already poked the worker about. The input
    /// callback signals `ProcessNow` whenever the shared `audio_buffer` has
    /// grown by another `UPDATE_INTERVAL_SAMPLES` past this value.
    samples_signalled: Arc<Mutex<usize>>,
}

pub struct VoiceSessionState {
    pub stream: Option<SendStream>,
    pub audio_buffer: Arc<Mutex<Vec<f32>>>,
    pub jvm: Arc<jni::JavaVM>,
    pub target_ref: GlobalRef,
    pub last_level_sent: Arc<Mutex<std::time::Instant>>,
    /// Present only while a streaming-mode recording is in progress.
    pub stream_state: Option<StreamState>,
}

fn notify_status(env: &mut JNIEnv, obj: &JObject, msg: &str) {
    if let Ok(jmsg) = env.new_string(msg) {
        let _ = env.call_method(
            obj,
            "onStatusUpdate",
            "(Ljava/lang/String;)V",
            &[(&jmsg).into()],
        );
    }
}

fn notify_level(env: &mut JNIEnv, obj: &JObject, level: f32) {
    let _ = env.call_method(obj, "onAudioLevel", "(F)V", &[level.into()]);
}

fn notify_text(env: &mut JNIEnv, obj: &JObject, text: &str) {
    if let Ok(jtxt) = env.new_string(text) {
        let _ = env.call_method(
            obj,
            "onTextTranscribed",
            "(Ljava/lang/String;)V",
            &[(&jtxt).into()],
        );
    }
}

fn notify_partial(env: &mut JNIEnv, obj: &JObject, text: &str) {
    if let Ok(jtxt) = env.new_string(text) {
        let _ = env.call_method(
            obj,
            "onPartialText",
            "(Ljava/lang/String;)V",
            &[(&jtxt).into()],
        );
    }
}

pub fn init_session(env: JNIEnv, target: JObject) -> VoiceSessionState {
    android_logger::init_once(
        android_logger::Config::default().with_max_level(log::LevelFilter::Info),
    );

    let vm = env.get_java_vm().expect("Failed to get JavaVM");
    let vm_arc = Arc::new(vm);
    let target_ref = env.new_global_ref(&target).expect("Failed to ref target");

    let state = VoiceSessionState {
        stream: None,
        audio_buffer: Arc::new(Mutex::new(Vec::new())),
        jvm: vm_arc.clone(),
        target_ref: target_ref.clone(),
        last_level_sent: Arc::new(Mutex::new(std::time::Instant::now())),
        stream_state: None,
    };

    // Load engine in background
    let vm_clone = vm_arc.clone();
    let target_ref_clone = target_ref.clone();

    std::thread::spawn(move || {
        let _ = engine::ensure_loaded_from_thread(&vm_clone, &target_ref_clone);
    });

    state
}

pub fn start_recording(mut env: JNIEnv, state: &mut VoiceSessionState, streaming: bool) {
    let host = cpal::default_host();
    let device = match host.default_input_device() {
        Some(d) => d,
        None => {
            notify_status(
                &mut env,
                state.target_ref.as_obj(),
                "Error: no microphone available. Check permissions.",
            );
            return;
        }
    };

    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: cpal::SampleRate(16000),
        buffer_size: cpal::BufferSize::Default,
    };

    state.audio_buffer.lock().unwrap().clear();

    // If a previous streaming worker is somehow still around (e.g. a window
    // dismiss happened between EndOfUtterance and Ready), retire it before
    // starting a new one so its stale onPartialText calls cannot land in
    // the freshly-attached input field.
    if let Some(prev) = state.stream_state.take() {
        prev.active.store(false, Ordering::Release);
        drop(prev.worker_tx);
    }

    let stream_state_for_session = if streaming {
        let (tx, rx) = crossbeam_channel::unbounded();
        let active = Arc::new(AtomicBool::new(true));
        let samples_signalled = Arc::new(Mutex::new(0usize));

        let jvm_w = state.jvm.clone();
        let target_ref_w = state.target_ref.clone();
        let active_w = active.clone();
        let audio_buffer_w = state.audio_buffer.clone();
        std::thread::spawn(move || {
            run_streaming_worker(jvm_w, target_ref_w, active_w, audio_buffer_w, rx);
        });

        Some(StreamState {
            worker_tx: tx,
            active,
            samples_signalled,
        })
    } else {
        None
    };

    let buffer_clone = state.audio_buffer.clone();
    let jvm = state.jvm.clone();
    let target_ref = state.target_ref.clone();
    let last_sent = state.last_level_sent.clone();
    let stream_state_cb = stream_state_for_session
        .as_ref()
        .map(|ss| (ss.worker_tx.clone(), ss.samples_signalled.clone()));

    let stream = device.build_input_stream(
        &config,
        move |data: &[f32], _: &_| {
            let mut buf = buffer_clone.lock().unwrap();
            buf.extend_from_slice(data);
            let buf_len = buf.len();
            drop(buf);

            // RMS level (mic indicator)
            let mut sum = 0.0f32;
            for &x in data {
                sum += x * x;
            }
            let rms = (sum / (data.len() as f32)).sqrt();
            let level = (rms * 6.0).clamp(0.0, 1.0);

            let mut last = last_sent.lock().unwrap();
            if last.elapsed() >= std::time::Duration::from_millis(50) {
                *last = std::time::Instant::now();
                if let Ok(mut env) = jvm.attach_current_thread() {
                    let obj = target_ref.as_obj();
                    notify_level(&mut env, obj, level);
                }
            }
            drop(last);

            // Streaming-mode dispatch: every UPDATE_INTERVAL_SAMPLES of new
            // audio, poke the worker to re-transcribe the full accumulated
            // buffer. The worker reads the buffer directly and coalesces
            // queued ProcessNow messages so a slow worker doesn't pile up.
            if let Some((tx, samples_signalled_arc)) = &stream_state_cb {
                let mut samples_signalled = samples_signalled_arc.lock().unwrap();
                if buf_len >= *samples_signalled + UPDATE_INTERVAL_SAMPLES as usize {
                    let _ = tx.send(WorkerMsg::ProcessNow);
                    *samples_signalled = buf_len;
                }
            }
        },
        |e| log::error!("Stream err: {}", e),
        None,
    );

    match stream {
        Ok(s) => {
            s.play().ok();
            state.stream = Some(SendStream(s));
            state.stream_state = stream_state_for_session;
            notify_status(&mut env, state.target_ref.as_obj(), "Listening...");
        }
        Err(e) => {
            // Clean up the worker we just spawned so it doesn't sit on the
            // engine waiting for chunks that will never arrive.
            if let Some(ss) = stream_state_for_session {
                ss.active.store(false, Ordering::Release);
                drop(ss.worker_tx);
            }
            notify_status(
                &mut env,
                state.target_ref.as_obj(),
                &format!("Error: failed to open microphone: {}", e),
            );
        }
    }
}

fn run_streaming_worker(
    jvm: Arc<jni::JavaVM>,
    target_ref: GlobalRef,
    active: Arc<AtomicBool>,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    rx: Receiver<WorkerMsg>,
) {
    let mut env = match jvm.attach_current_thread() {
        Ok(e) => e,
        Err(e) => {
            log::error!("Streaming worker failed to attach JNI thread: {}", e);
            return;
        }
    };
    let obj = target_ref.as_obj();

    // Engine should already be loaded by init_session's background thread.
    // If the user managed to start recording before that finished, block
    // here until it's ready (audio chunks will queue up in `rx`).
    if engine::get_engine().is_none() {
        if engine::ensure_loaded(&mut env, obj).is_err() {
            return;
        }
    }
    let engine_arc = match engine::get_engine() {
        Some(e) => e,
        None => return,
    };

    let mut last_emitted: String = String::new();

    loop {
        let first = match rx.recv() {
            Ok(m) => m,
            Err(_) => break,
        };

        // Coalesce any queued messages: a slow transcription run may have
        // accumulated several ProcessNow pokes (and possibly an EOU) in the
        // channel. Process the latest buffer state once, then break out if
        // EOU was seen.
        let mut should_process = matches!(first, WorkerMsg::ProcessNow);
        let mut is_eou = matches!(first, WorkerMsg::EndOfUtterance);
        while let Ok(extra) = rx.try_recv() {
            match extra {
                WorkerMsg::ProcessNow => should_process = true,
                WorkerMsg::EndOfUtterance => is_eou = true,
            }
        }
        if is_eou {
            // EOU also triggers a final re-transcribe of whatever audio is
            // currently in the buffer, capturing any speech recorded after
            // the last ProcessNow poke.
            should_process = true;
        }

        if should_process && active.load(Ordering::Acquire) {
            let samples = audio_buffer.lock().unwrap().clone();
            if !samples.is_empty() {
                let res = {
                    let mut eng = engine_arc.lock().unwrap();
                    eng.transcribe_samples(samples, None)
                };
                match res {
                    Ok(r) => {
                        let text = r.text.trim().to_string();
                        if !text.is_empty()
                            && text != last_emitted
                            && active.load(Ordering::Acquire)
                        {
                            last_emitted = text.clone();
                            notify_partial(&mut env, obj, &text);
                        }
                    }
                    Err(e) => {
                        log::warn!("Streaming transcription error: {}", e);
                    }
                }
            }
        }

        if is_eou {
            if active.load(Ordering::Acquire) {
                notify_status(&mut env, obj, "Ready");
                // Empty-text "finalize" call: the Java handler treats this
                // as end-of-streaming, promoting whatever composing text is
                // still on screen to committed text and adding a trailing
                // space.
                notify_text(&mut env, obj, "");
            }
            break;
        }
    }
}

pub fn stop_recording(mut env: JNIEnv, state: &mut VoiceSessionState) {
    state.stream = None;

    if let Some(stream_state) = state.stream_state.take() {
        // Streaming mode: signal end-of-utterance. The worker will do one
        // final transcribe of the current audio buffer (capturing any
        // audio recorded after the last ProcessNow poke) and then emit the
        // EOU marker.
        let _ = stream_state.worker_tx.send(WorkerMsg::EndOfUtterance);
        // Drop tx; worker exits after EndOfUtterance is processed.

        notify_status(&mut env, state.target_ref.as_obj(), "Transcribing...");
        return;
    }

    // Non-streaming (legacy batch) mode: transcribe the full buffer in one
    // shot and emit a single onTextTranscribed.
    let buffer = state.audio_buffer.lock().unwrap().clone();
    if buffer.is_empty() {
        notify_status(
            &mut env,
            state.target_ref.as_obj(),
            "Error: no audio recorded. Check microphone permissions.",
        );
        return;
    }

    let jvm = state.jvm.clone();
    let target_ref = state.target_ref.clone();

    notify_status(&mut env, target_ref.as_obj(), "Transcribing...");

    std::thread::spawn(move || {
        let mut env = match jvm.attach_current_thread() {
            Ok(e) => e,
            Err(_) => return,
        };
        let obj = target_ref.as_obj();

        if engine::get_engine().is_none() {
            if engine::ensure_loaded(&mut env, obj).is_err() {
                return;
            }
        }

        if let Some(eng_arc) = engine::get_engine() {
            let res = {
                let mut eng = eng_arc.lock().unwrap();
                eng.transcribe_samples(buffer, None)
            };

            match res {
                Ok(r) => {
                    notify_status(&mut env, obj, "Ready");
                    notify_text(&mut env, obj, &r.text);
                }
                Err(e) => notify_status(&mut env, obj, &format!("Error: {}", e)),
            }
        } else {
            notify_status(&mut env, obj, "Error: model not loaded");
        }
    });
}

pub fn cancel_recording(mut env: JNIEnv, state: &mut VoiceSessionState) {
    state.stream = None;
    state.audio_buffer.lock().unwrap().clear();
    if let Some(stream_state) = state.stream_state.take() {
        // Tell the worker to stop emitting; it will drain its queue and exit
        // (any in-flight chunk's transcription is wasted but harmless).
        stream_state.active.store(false, Ordering::Release);
        drop(stream_state.worker_tx);
    }
    notify_status(&mut env, state.target_ref.as_obj(), "Canceled");
}
