use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{Receiver, Sender};
use jni::objects::{GlobalRef, JObject};
use jni::JNIEnv;
use transcribe_rs::engines::parakeet::{ParakeetInferenceParams, TimestampGranularity};
use transcribe_rs::TranscriptionEngine;

use crate::engine;

pub struct SendStream(#[allow(dead_code)] pub cpal::Stream);
unsafe impl Send for SendStream {}
unsafe impl Sync for SendStream {}

/// Trigger transcription every 2 s of new audio (matches subtitle.rs default).
const UPDATE_INTERVAL_SAMPLES: u64 = 32_000;
/// Keep the trailing 3 s of audio as context across chunks so word boundaries
/// straddling an update boundary still get correct acoustic context on the
/// next pass. The dedup logic uses word timestamps to avoid emitting them
/// twice.
const CONTEXT_KEEP_SAMPLES: usize = 48_000;

enum WorkerMsg {
    Chunk(Vec<f32>, f64),
    EndOfUtterance,
}

pub struct StreamState {
    worker_tx: Sender<WorkerMsg>,
    active: Arc<AtomicBool>,
    total_samples: Arc<Mutex<u64>>,
    last_process_sample: Arc<Mutex<u64>>,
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
        let total_samples = Arc::new(Mutex::new(0u64));
        let last_process_sample = Arc::new(Mutex::new(0u64));

        let jvm_w = state.jvm.clone();
        let target_ref_w = state.target_ref.clone();
        let active_w = active.clone();
        std::thread::spawn(move || {
            run_streaming_worker(jvm_w, target_ref_w, active_w, rx);
        });

        Some(StreamState {
            worker_tx: tx,
            active,
            total_samples,
            last_process_sample,
        })
    } else {
        None
    };

    let buffer_clone = state.audio_buffer.clone();
    let jvm = state.jvm.clone();
    let target_ref = state.target_ref.clone();
    let last_sent = state.last_level_sent.clone();
    let stream_state_cb = stream_state_for_session.as_ref().map(|ss| {
        (
            ss.worker_tx.clone(),
            ss.total_samples.clone(),
            ss.last_process_sample.clone(),
        )
    });

    let stream = device.build_input_stream(
        &config,
        move |data: &[f32], _: &_| {
            let mut buf = buffer_clone.lock().unwrap();
            buf.extend_from_slice(data);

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
            // audio, snapshot the rolling buffer (which includes
            // CONTEXT_KEEP_SAMPLES of overlap from the previous chunk) and
            // hand it to the worker for transcription.
            if let Some((tx, total_samples_arc, last_proc_arc)) = &stream_state_cb {
                let mut total = total_samples_arc.lock().unwrap();
                *total += data.len() as u64;
                let mut last_proc = last_proc_arc.lock().unwrap();
                if *total >= *last_proc + UPDATE_INTERVAL_SAMPLES {
                    let buffer_len = buf.len();
                    let start_time = (*total as f64 - buffer_len as f64) / 16000.0;
                    let chunk: Vec<f32> = buf.clone();
                    let _ = tx.send(WorkerMsg::Chunk(chunk, start_time));
                    *last_proc = *total;
                    if buffer_len > CONTEXT_KEEP_SAMPLES {
                        let keep_idx = buffer_len - CONTEXT_KEEP_SAMPLES;
                        let new_buf = buf[keep_idx..].to_vec();
                        *buf = new_buf;
                    }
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

    let mut last_committed_end = 0.0f64;

    while let Ok(msg) = rx.recv() {
        match msg {
            WorkerMsg::Chunk(samples, start_time) => {
                if !active.load(Ordering::Acquire) {
                    continue;
                }

                let params = ParakeetInferenceParams {
                    timestamp_granularity: TimestampGranularity::Word,
                };
                let res = {
                    let mut eng = engine_arc.lock().unwrap();
                    eng.transcribe_samples(samples, Some(params))
                };

                let r = match res {
                    Ok(r) => r,
                    Err(e) => {
                        log::warn!("Streaming chunk transcription error: {}", e);
                        continue;
                    }
                };

                let mut new_text = String::new();
                let mut max_end_in_chunk = last_committed_end;

                if let Some(segments) = r.segments {
                    for seg in segments {
                        let abs_start = start_time + seg.start as f64;
                        let abs_end = start_time + seg.end as f64;
                        // Only emit words whose start is at or beyond what
                        // we've already committed (with a 50 ms tolerance
                        // for float jitter).
                        if abs_start >= last_committed_end - 0.05 {
                            if !new_text.is_empty() {
                                new_text.push(' ');
                            }
                            new_text.push_str(&seg.text);
                            if abs_end > max_end_in_chunk {
                                max_end_in_chunk = abs_end;
                            }
                        }
                    }
                }

                let trimmed = new_text.trim();
                if !trimmed.is_empty() && active.load(Ordering::Acquire) {
                    last_committed_end = max_end_in_chunk;
                    notify_partial(&mut env, obj, trimmed);
                }
            }
            WorkerMsg::EndOfUtterance => {
                if active.load(Ordering::Acquire) {
                    notify_status(&mut env, obj, "Ready");
                    // Empty-text "finalize" call: the Java handler skips the
                    // actual commit when text is empty but still runs the
                    // post-utterance cleanup (audio focus, switch-back, UI
                    // reset).
                    notify_text(&mut env, obj, "");
                }
                break;
            }
        }
    }
}

pub fn stop_recording(mut env: JNIEnv, state: &mut VoiceSessionState) {
    state.stream = None;

    if let Some(stream_state) = state.stream_state.take() {
        // Streaming mode: flush remaining audio (anything since the last
        // 2 s trigger) and signal end of utterance.
        let buffer = state.audio_buffer.lock().unwrap().clone();
        let total = *stream_state.total_samples.lock().unwrap();
        let last_proc = *stream_state.last_process_sample.lock().unwrap();
        if !buffer.is_empty() && total > last_proc {
            let start_time = (total as f64 - buffer.len() as f64) / 16000.0;
            let _ = stream_state.worker_tx.send(WorkerMsg::Chunk(buffer, start_time));
        }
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
