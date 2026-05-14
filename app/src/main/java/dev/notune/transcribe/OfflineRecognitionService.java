package dev.notune.transcribe;

import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.RemoteException;
import android.speech.RecognitionService;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.util.Log;

import java.util.ArrayList;

/**
 * System-level offline recognition service. Hosts that bind to
 * {@code android.speech.RecognitionService} (e.g. Samsung Keyboard's voice-
 * typing picker, AOSP's Settings.Secure.VOICE_RECOGNITION_SERVICE) talk to
 * Offline Voice Input through this class.
 *
 * The service reuses the same Rust/Parakeet pipeline that drives the IME and
 * RecognizeActivity. Only one binder session is active at a time per service
 * instance; the framework already serialises calls per-binder.
 */
public class OfflineRecognitionService extends RecognitionService {
    private static final String TAG = "OfflineVoiceInput";

    static {
        try {
            System.loadLibrary("c++_shared");
            System.loadLibrary("onnxruntime");
            System.loadLibrary("android_transcribe_app");
        } catch (UnsatisfiedLinkError e) {
            Log.e(TAG, "Failed to load native libraries", e);
        }
    }

    private volatile Callback activeCallback;
    private volatile boolean wantsPartials;
    private volatile boolean inited;
    /**
     * Latest streaming hypothesis published by the Rust worker. Each chunk
     * delivers the model's best transcription of the entire utterance-so-far
     * (the worker re-transcribes the full accumulated audio per chunk), so
     * this string is always the cumulative current transcript - no
     * accumulator needed. Guarded by {@code synchronized (this)}.
     */
    private String lastHypothesis = "";

    @Override
    public void onCreate() {
        super.onCreate();
        try {
            initNative(this);
            inited = true;
        } catch (Throwable t) {
            Log.e(TAG, "initNative failed", t);
        }
    }

    @Override
    public void onDestroy() {
        try {
            cleanupNative();
        } catch (Throwable ignored) {
        }
        super.onDestroy();
    }

    @Override
    protected void onStartListening(Intent recognizerIntent, Callback listener) {
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            try {
                listener.error(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS);
            } catch (RemoteException ignored) {
            }
            return;
        }
        if (!inited) {
            try {
                listener.error(SpeechRecognizer.ERROR_CLIENT);
            } catch (RemoteException ignored) {
            }
            return;
        }

        synchronized (this) {
            lastHypothesis = "";
        }
        activeCallback = listener;
        wantsPartials = recognizerIntent != null
                && recognizerIntent.getBooleanExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false);

        try {
            listener.readyForSpeech(Bundle.EMPTY);
        } catch (RemoteException ignored) {
        }

        try {
            startRecording(wantsPartials);
        } catch (Throwable t) {
            Log.e(TAG, "startRecording failed", t);
            activeCallback = null;
            try {
                listener.error(SpeechRecognizer.ERROR_AUDIO);
            } catch (RemoteException ignored) {
            }
        }
    }

    @Override
    protected void onStopListening(Callback listener) {
        try {
            stopRecording();
        } catch (Throwable t) {
            Log.w(TAG, "stopRecording failed", t);
        }
    }

    @Override
    protected void onCancel(Callback listener) {
        activeCallback = null;
        try {
            cancelRecording();
        } catch (Throwable t) {
            Log.w(TAG, "cancelRecording failed, falling back to stopRecording", t);
            try {
                stopRecording();
            } catch (Throwable ignored) {
            }
        }
    }

    public void onStatusUpdate(String status) {
        Log.d(TAG, "status: " + status);
    }

    public void onAudioLevel(float level) {
        Callback cb = activeCallback;
        if (cb == null) return;
        float db = (level <= 0f) ? -80f : (float) (20.0 * Math.log10(level));
        if (db < -80f) db = -80f;
        if (db > 0f) db = 0f;
        try {
            cb.rmsChanged(db);
        } catch (RemoteException ignored) {
        }
    }

    /**
     * Called from the Rust streaming worker each time a new transcription
     * pass over the full accumulated audio completes. {@code text} is the
     * model's current best hypothesis for the entire utterance-so-far and
     * supersedes any previous one. Forwarded as a partialResults bundle to
     * the SpeechRecognizer caller and remembered so the EOU
     * onTextTranscribed("") call can deliver it as the final result.
     */
    public void onPartialText(String text) {
        if (text == null) text = "";
        synchronized (this) {
            lastHypothesis = text;
        }
        Callback cb = activeCallback;
        if (cb == null || !wantsPartials || text.isEmpty()) return;

        Bundle b = new Bundle();
        ArrayList<CharSequence> results = new ArrayList<>();
        results.add(text);
        b.putCharSequenceArrayList(SpeechRecognizer.RESULTS_RECOGNITION, results);
        try {
            cb.partialResults(b);
        } catch (RemoteException ignored) {
        }
    }

    /**
     * Called from the Rust worker as the terminal callback for each
     * recognition session. In non-streaming mode {@code text} is the full
     * transcript. In streaming mode the worker emits an empty string at
     * end-of-utterance after delivering the final hypothesis via
     * {@link #onPartialText}; in that case the final transcript is the
     * latest hypothesis we received.
     */
    public void onTextTranscribed(String text) {
        Callback cb = activeCallback;
        activeCallback = null;
        if (cb == null) return;

        String finalText;
        if (text != null && !text.isEmpty()) {
            finalText = text;
        } else {
            synchronized (this) {
                finalText = lastHypothesis;
            }
        }

        if (finalText.isEmpty()) {
            try {
                cb.error(SpeechRecognizer.ERROR_NO_MATCH);
            } catch (RemoteException ignored) {
            }
            return;
        }

        Bundle b = new Bundle();
        ArrayList<CharSequence> results = new ArrayList<>();
        results.add(finalText);
        b.putCharSequenceArrayList(SpeechRecognizer.RESULTS_RECOGNITION, results);
        try {
            cb.results(b);
        } catch (RemoteException ignored) {
        }
    }

    private native void initNative(OfflineRecognitionService service);
    private native void cleanupNative();
    private native void startRecording(boolean streaming);
    private native void stopRecording();
    private native void cancelRecording();
}
