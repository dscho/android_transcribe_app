# Quick-test minify rules. Keep everything Rust touches via JNI.
#
# The native code in src/*.rs invokes Java callbacks by name and signature
# (env.call_method on "onStatusUpdate", "onTextTranscribed", "onAudioLevel",
# "onSubtitleText"), and Java declares matching native methods that the Rust
# side resolves with the historic Java_dev_notune_transcribe_<Class>_<method>
# symbol names. R8 must not rename or strip any of these.
-keep class dev.notune.transcribe.** { *; }
-keepclasseswithmembernames class * { native <methods>; }

# ONNX Runtime uses reflection internally for native bindings.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Default Android attributes useful for stack traces.
-keepattributes SourceFile,LineNumberTable,*Annotation*,Signature,Exceptions,InnerClasses
