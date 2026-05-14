use std::sync::Mutex;

use jni::objects::{JClass, JObject};
use jni::sys::jboolean;
use jni::JNIEnv;
use once_cell::sync::Lazy;

use crate::voice_session::{self, VoiceSessionState};

static RECOG_SVC_STATE: Lazy<Mutex<Option<VoiceSessionState>>> = Lazy::new(|| Mutex::new(None));

#[no_mangle]
pub unsafe extern "system" fn Java_dev_notune_transcribe_OfflineRecognitionService_initNative(
    env: JNIEnv,
    _class: JClass,
    service: JObject,
) {
    let state = voice_session::init_session(env, service);
    *RECOG_SVC_STATE.lock().unwrap() = Some(state);
}

#[no_mangle]
pub unsafe extern "system" fn Java_dev_notune_transcribe_OfflineRecognitionService_cleanupNative(
    _env: JNIEnv,
    _class: JClass,
) {
    *RECOG_SVC_STATE.lock().unwrap() = None;
}

#[no_mangle]
pub unsafe extern "system" fn Java_dev_notune_transcribe_OfflineRecognitionService_startRecording(
    env: JNIEnv,
    _class: JClass,
    streaming: jboolean,
) {
    let mut guard = RECOG_SVC_STATE.lock().unwrap();
    if let Some(state) = guard.as_mut() {
        voice_session::start_recording(env, state, streaming != 0);
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_dev_notune_transcribe_OfflineRecognitionService_stopRecording(
    env: JNIEnv,
    _class: JClass,
) {
    let mut guard = RECOG_SVC_STATE.lock().unwrap();
    if let Some(state) = guard.as_mut() {
        voice_session::stop_recording(env, state);
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_dev_notune_transcribe_OfflineRecognitionService_cancelRecording(
    env: JNIEnv,
    _class: JClass,
) {
    let mut guard = RECOG_SVC_STATE.lock().unwrap();
    if let Some(state) = guard.as_mut() {
        voice_session::cancel_recording(env, state);
    }
}
