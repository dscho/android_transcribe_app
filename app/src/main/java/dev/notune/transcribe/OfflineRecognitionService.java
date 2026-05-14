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
     * Cumulative transcript built from incremental {@code onPartialText}
     * batches. Used both as the source for {@code partialResults(...)}
     * (so callers see the full text-so-far on every partial, not just the
     * newest words) and as a fallback final result when streaming-mode
     * end-of-utterance arrives as {@code onTextTranscribed("")}.
     * Guarded by {@code synchronized (this)}.
     */
    private final StringBuilder accumulator = new StringBuilder();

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
            accumulator.setLength(0);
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
     * Called from the Rust streaming worker with each incremental batch of
     * newly-transcribed words (already de-duplicated against earlier chunks
     * via word-level timestamps on the Rust side). Append to the running
     * accumulator and republish the cumulative transcript as a partial.
     */
    public void onPartialText(String text) {
        if (text == null || text.isEmpty()) return;
        Callback cb = activeCallback;
        if (cb == null || !wantsPartials) return;

        String snapshot;
        synchronized (this) {
            if (accumulator.length() > 0) {
                accumulator.append(' ');
            }
            accumulator.append(text);
            snapshot = accumulator.toString();
        }

        Bundle b = new Bundle();
        ArrayList<CharSequence> results = new ArrayList<>();
        results.add(snapshot);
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
     * end-of-utterance after delivering the words via {@link #onPartialText};
     * in that case the accumulator holds the full transcript.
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
                finalText = accumulator.toString();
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
