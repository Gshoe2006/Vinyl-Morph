plugins {
    id("com.android.application")  // its built-in Kotlin support compiles the app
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
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20260814")  // Android's own is a stub in unit tests
}
