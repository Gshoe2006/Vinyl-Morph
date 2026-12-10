# The page calls these through window.VinylMorphApp.
-keepclassmembers class io.github.gshoe2006.vinylmorph.PageBridge {
    @android.webkit.JavascriptInterface <methods>;
}

# The QR code scanner (ML Kit through Google Play services) builds its client
# by reflection; shrinking it made Scan QR code crash in release builds.
-keep class com.google.mlkit.** { *; }
-keep class com.google.android.gms.internal.mlkit_code_scanner.** { *; }
