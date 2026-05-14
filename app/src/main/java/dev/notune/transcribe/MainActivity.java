package dev.notune.transcribe;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.Settings;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.util.Log;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.TextView;
import android.widget.LinearLayout;
import android.widget.Switch;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;

public class MainActivity extends Activity {
    private static final String TAG = "MainActivity";
    private static final int PERM_REQ_CODE = 101;

    static {
        try {
            System.loadLibrary("c++_shared");
            System.loadLibrary("onnxruntime");
        } catch (UnsatisfiedLinkError e) {
            Log.w(TAG, "Failed to load dependencies (c++_shared or onnxruntime)", e);
        }
        System.loadLibrary("android_transcribe_app");
    }

    private TextView statusText;
    private Button grantButton;
    private View permsCard;
    private Button startSubsButton;
    private Button recognitionTestButton;
    private TextView recognitionTestStatus;
    private SpeechRecognizer testRecognizer;
    private boolean isTesting = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        statusText = findViewById(R.id.text_status);
        permsCard = findViewById(R.id.card_permissions);
        grantButton = findViewById(R.id.btn_grant_perms);
        startSubsButton = findViewById(R.id.btn_subs_start);
        Button imeSettingsButton = findViewById(R.id.btn_ime_settings);

        grantButton.setOnClickListener(v -> checkAndRequestPermissions());
        
        imeSettingsButton.setOnClickListener(v -> {
             Intent intent = new Intent(Settings.ACTION_INPUT_METHOD_SETTINGS);
             startActivity(intent);
        });

        startSubsButton.setOnClickListener(v -> {
            Intent intent = new Intent(this, LiveSubtitleActivity.class);
            startActivity(intent);
        });

        recognitionTestButton = findViewById(R.id.btn_recognition_test);
        recognitionTestStatus = findViewById(R.id.text_recognition_test_status);
        recognitionTestButton.setOnClickListener(v -> {
            if (isTesting) {
                stopRecognitionTest();
            } else {
                startRecognitionTest();
            }
        });

        Switch autoRecordSwitch = findViewById(R.id.switch_auto_record);
        File autoRecordFile = new File(getFilesDir(), "auto_record");
        autoRecordSwitch.setChecked(autoRecordFile.exists());
        autoRecordSwitch.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (isChecked) {
                try {
                    autoRecordFile.createNewFile();
                } catch (IOException e) {
                    Log.e(TAG, "Failed to create auto_record file", e);
                }
            } else {
                autoRecordFile.delete();
            }
        });

        Switch selectTranscriptionSwitch = findViewById(R.id.switch_select_transcription);
        File selectTranscriptionFile = new File(getFilesDir(), "select_transcription");
        selectTranscriptionSwitch.setChecked(selectTranscriptionFile.exists());
        selectTranscriptionSwitch.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (isChecked) {
                try {
                    selectTranscriptionFile.createNewFile();
                } catch (IOException e) {
                    Log.e(TAG, "Failed to create select_transcription file", e);
                }
            } else {
                selectTranscriptionFile.delete();
            }
        });

        Switch pauseAudioSwitch = findViewById(R.id.switch_pause_audio);
        File pauseAudioFile = new File(getFilesDir(), "pause_audio");
        pauseAudioSwitch.setChecked(pauseAudioFile.exists());
        pauseAudioSwitch.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (isChecked) {
                try {
                    pauseAudioFile.createNewFile();
                } catch (IOException e) {
                    Log.e(TAG, "Failed to create pause_audio file", e);
                }
            } else {
                pauseAudioFile.delete();
            }
        });

        // Initial check
        updatePermissionUI();
        
        // Start init
        initNative(this);
    }

    @Override
    protected void onResume() {
        super.onResume();
        updatePermissionUI();
    }

    private void updatePermissionUI() {
        boolean hasAudio = checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        if (hasAudio) {
            permsCard.setVisibility(View.GONE);
        } else {
            permsCard.setVisibility(View.VISIBLE);
        }
    }

    private void checkAndRequestPermissions() {
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{android.Manifest.permission.RECORD_AUDIO}, PERM_REQ_CODE);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == PERM_REQ_CODE) {
            updatePermissionUI();
        }
    }

    // Called from Rust
    public void onStatusUpdate(String status) {
        runOnUiThread(() -> {
            statusText.setText("Status: " + status);
            if ("Ready".equals(status)) {
                startSubsButton.setEnabled(true);
            }
        });
    }

    private void startRecognitionTest() {
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            recognitionTestStatus.setText("Grant microphone permission first.");
            return;
        }
        if (testRecognizer != null) {
            try { testRecognizer.destroy(); } catch (Throwable ignored) {}
            testRecognizer = null;
        }
        ComponentName comp = new ComponentName(
            getPackageName(),
            "dev.notune.transcribe.OfflineRecognitionService");
        try {
            testRecognizer = SpeechRecognizer.createSpeechRecognizer(this, comp);
        } catch (Throwable t) {
            recognitionTestStatus.setText("createSpeechRecognizer failed: " + t.getMessage());
            return;
        }
        testRecognizer.setRecognitionListener(new RecognitionListener() {
            @Override public void onReadyForSpeech(Bundle params) {
                recognitionTestStatus.setText("Ready for speech (speak now).");
            }
            @Override public void onBeginningOfSpeech() {
                recognitionTestStatus.setText("Beginning of speech.");
            }
            @Override public void onRmsChanged(float rmsdB) {}
            @Override public void onBufferReceived(byte[] buffer) {}
            @Override public void onEndOfSpeech() {
                recognitionTestStatus.setText("End of speech. Processing...");
            }
            @Override public void onError(int error) {
                recognitionTestStatus.setText("Error: " + errorToString(error));
                finishRecognitionTest();
            }
            @Override public void onResults(Bundle results) {
                ArrayList<String> matches = results.getStringArrayList(
                    SpeechRecognizer.RESULTS_RECOGNITION);
                String text = (matches != null && !matches.isEmpty())
                    ? matches.get(0) : "(empty)";
                recognitionTestStatus.setText("Final: " + text);
                finishRecognitionTest();
            }
            @Override public void onPartialResults(Bundle partialResults) {
                ArrayList<String> matches = partialResults.getStringArrayList(
                    SpeechRecognizer.RESULTS_RECOGNITION);
                String text = (matches != null && !matches.isEmpty())
                    ? matches.get(0) : "";
                recognitionTestStatus.setText("Partial: " + text);
            }
            @Override public void onEvent(int eventType, Bundle params) {}
        });
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                      RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        try {
            testRecognizer.startListening(intent);
        } catch (Throwable t) {
            recognitionTestStatus.setText("startListening failed: " + t.getMessage());
            finishRecognitionTest();
            return;
        }
        isTesting = true;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        recognitionTestButton.setText(R.string.btn_recognition_test_stop);
        recognitionTestStatus.setText("Starting...");
    }

    private void stopRecognitionTest() {
        if (testRecognizer != null) {
            try { testRecognizer.stopListening(); } catch (Throwable ignored) {}
        }
    }

    private void finishRecognitionTest() {
        isTesting = false;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        recognitionTestButton.setText(R.string.btn_recognition_test_start);
        if (testRecognizer != null) {
            try { testRecognizer.destroy(); } catch (Throwable ignored) {}
            testRecognizer = null;
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (testRecognizer != null) {
            try { testRecognizer.destroy(); } catch (Throwable ignored) {}
            testRecognizer = null;
        }
    }

    private static String errorToString(int code) {
        switch (code) {
            case SpeechRecognizer.ERROR_AUDIO: return "AUDIO";
            case SpeechRecognizer.ERROR_CLIENT: return "CLIENT";
            case SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS:
                return "INSUFFICIENT_PERMISSIONS";
            case SpeechRecognizer.ERROR_NETWORK: return "NETWORK";
            case SpeechRecognizer.ERROR_NETWORK_TIMEOUT: return "NETWORK_TIMEOUT";
            case SpeechRecognizer.ERROR_NO_MATCH: return "NO_MATCH";
            case SpeechRecognizer.ERROR_RECOGNIZER_BUSY: return "RECOGNIZER_BUSY";
            case SpeechRecognizer.ERROR_SERVER: return "SERVER";
            case SpeechRecognizer.ERROR_SPEECH_TIMEOUT: return "SPEECH_TIMEOUT";
            default: return "code " + code;
        }
    }

    private native void initNative(MainActivity activity);
}
