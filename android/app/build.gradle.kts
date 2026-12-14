plugins {
    id("com.android.application")  // its built-in Kotlin support compiles the app
    id("org.jetbrains.kotlin.plugin.compose")  // the AR viewer's screen
}

// The app's version follows the desktop app's (core.py), so each release's APK matches it.
val desktopVersion: String = Regex("""__version__ = "([0-9.]+)"""")
    .find(rootProject.file("../core.py").readText())!!.groupValues[1]
val versionParts = desktopVersion.split(".").map { it.toInt() } + listOf(0, 0)

android {
    namespace = "io.github.gshoe2006.vinylmorph"
    compileSdk = 37

    defaultConfig {
        applicationId = "io.github.gshoe2006.vinylmorph"
        minSdk = 29
        targetSdk = 37
        versionName = desktopVersion
        versionCode = versionParts[0] * 10000 + versionParts[1] * 100 + versionParts[2]
    }

    // An APK per chip type (about half the size), plus one with all of them:
    // phones (ARM) and the emulator (x86_64). No ARCore phone is 32-bit Intel.
    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a", "armeabi-v7a", "x86_64")
            isUniversalApk = true
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true  // compress the native code, so downloads stay small
            excludes += "lib/x86/**"  // keep 32-bit Intel out of the all-in-one APK too
        }
    }

    // Release builds are signed with the key in these environment variables
    // (CI keeps them as secrets); without them, a release build uses the debug key.
    val keystore = System.getenv("VM_ANDROID_KEYSTORE")
    signingConfigs {
        if (keystore != null) {
            create("release") {
                storeFile = file(keystore)
                storePassword = System.getenv("VM_ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("VM_ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("VM_ANDROID_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    lint {
        abortOnError = true
        warningsAsErrors = false
    }
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation("androidx.core:core-ktx:1.19.1")
    implementation("androidx.activity:activity-ktx:1.13.0")
    implementation("androidx.fragment:fragment-ktx:1.9.1")  // the code scanner pulls in an old one
    implementation("com.google.android.gms:play-services-code-scanner:16.1.0")
    // Seeing a 3D model in your room, without Google's AR viewer (ARCore + Filament)
    implementation("io.github.sceneview:arsceneview:4.79.0")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))  // 2026.12 needs compileSdk 37.1
    implementation("androidx.compose.foundation:foundation")  // the AR viewer's buttons
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20260814")  // Android's own is a stub in unit tests
}
