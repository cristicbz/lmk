# JNA (Android AAR + Direct Mapping)
-dontwarn java.awt.**
-dontwarn com.sun.jna.**
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-keepclassmembers class * extends com.sun.jna.Structure {
    public <fields>;
    public <init>(...);
}
-keepclassmembers class * implements com.sun.jna.Callback {
    *;
}

# UniFFI 0.33 generated Direct-Mapping bindings, JNA Structures & foreign callbacks
-keepattributes *Annotation*, InnerClasses, Signature
-keep class dev.lmk.ime.core.UniffiLib { *; }
-keep class dev.lmk.ime.core.UniffiLib$* { *; }
-keep class dev.lmk.ime.core.IntegrityCheckingUniffiLib { *; }
-keep class dev.lmk.ime.core.RustBuffer { *; }
-keep class dev.lmk.ime.core.RustBuffer$* { *; }
-keep class dev.lmk.ime.core.ForeignBytes { *; }
-keep class dev.lmk.ime.core.ForeignBytes$* { *; }
-keep class dev.lmk.ime.core.UniffiRustCallStatus { *; }
-keep class dev.lmk.ime.core.UniffiRustCallStatus$* { *; }
-keep class dev.lmk.ime.core.UniffiVTableCallbackInterface* { *; }
-keep class dev.lmk.ime.core.UniffiVTableCallbackInterface*$* { *; }
-keep interface dev.lmk.ime.core.UniffiCallback* { *; }
-keep interface dev.lmk.ime.core.UniffiForeignFuture* { *; }
-keep interface dev.lmk.ime.core.UniffiRustFuture* { *; }
-keep class dev.lmk.ime.core.uniffiCallbackInterface* { *; }
-keep class dev.lmk.ime.core.uniffiCallbackInterface*$* { *; }
-keep interface dev.lmk.ime.core.ImeListener { *; }

# App-side kotlinx.serialization (HTTP model manifest.json & DataStore settings only — zero FFI JSON)
-dontnote kotlinx.serialization.AnnotationsKt
-keep,includedescriptorclasses class dev.lmk.ime.core.ModelManifest** { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LexiconManifestEntry$* { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LexiconManifestEntry { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.EmojiKeyword* { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LanguagesFileWrapper$* { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LanguagesFileWrapper { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LanguageFileItem$* { *; }
-keep,includedescriptorclasses class dev.lmk.ime.core.LanguageFileItem { *; }
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
