package io.github.gshoe2006.vinylmorph

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.os.Build
import androidx.core.content.edit
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/** A release on GitHub with an APK attached. */
data class Release(val version: String, val apkUrl: String, val sha256: String? = null)

/**
 * Checks GitHub once a day for a newer release and offers its APK. The app is
 * installed outside the Play Store, so nothing else would say so.
 */
object Updates {
    private const val LATEST = "https://api.github.com/repos/Gshoe2006/Vinyl-Morph/releases/latest"
    private const val DAY_MS = 24 * 60 * 60 * 1000L

    fun check(activity: Activity) {
        val prefs = activity.getSharedPreferences("updates", Context.MODE_PRIVATE)
        if (System.currentTimeMillis() - prefs.getLong("checked", 0) < DAY_MS) return
        val current = activity.packageManager.getPackageInfo(activity.packageName, 0).versionName ?: return
        thread(name = "updates", isDaemon = true) {
            val release = try {
                parse(fetch(), Build.SUPPORTED_ABIS.toList())
            } catch (e: Exception) {
                return@thread  // offline, or GitHub is busy: try again next time
            }
            activity.runOnUiThread {
                if (activity.isFinishing || activity.isDestroyed) return@runOnUiThread  // ask on the next screen
                prefs.edit { putLong("checked", System.currentTimeMillis()) }
                if (release != null && isNewer(release.version, current) &&
                    release.version != prefs.getString("skipped", null)) {
                    offer(activity, release, prefs)
                }
            }
        }
    }

    private fun fetch(): String {
        val conn = URL(LATEST).openConnection() as HttpURLConnection
        conn.connectTimeout = 8000
        conn.readTimeout = 8000
        conn.setRequestProperty("Accept", "application/vnd.github+json")
        try {
            if (conn.responseCode != 200) throw java.io.IOException("HTTP ${conn.responseCode}")
            return conn.inputStream.bufferedReader().use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    /** Back from allowing Vinyl-Morph to install apps: carry on with the update. */
    fun resumePending(activity: Activity) {
        val prefs = activity.getSharedPreferences("updates", Context.MODE_PRIVATE)
        val version = prefs.getString("pending_version", null) ?: return
        if (!activity.packageManager.canRequestPackageInstalls()) return
        val release = Release(version, prefs.getString("pending_url", null) ?: return,
            prefs.getString("pending_sha256", null))
        prefs.edit { remove("pending_version"); remove("pending_url"); remove("pending_sha256") }
        Installer.install(activity, release)
    }

    private fun offer(activity: Activity, release: Release, prefs: android.content.SharedPreferences) {
        AlertDialog.Builder(activity)
            .setTitle(activity.getString(R.string.update_title, release.version))
            .setMessage(R.string.update_message)
            .setPositiveButton(R.string.update_install) { _, _ ->
                if (!activity.packageManager.canRequestPackageInstalls()) {
                    // Picked up again in resumePending() once installing is allowed
                    prefs.edit {
                        putString("pending_version", release.version)
                        putString("pending_url", release.apkUrl)
                        putString("pending_sha256", release.sha256)
                    }
                }
                Installer.install(activity, release)
            }
            .setNeutralButton(R.string.update_skip) { _, _ -> prefs.edit { putString("skipped", release.version) } }
            .setNegativeButton(R.string.update_later, null)
            .show()
    }

    /** The chip types releases have an APK of their own for. */
    private val SPLIT_ABIS = listOf("arm64-v8a", "armeabi-v7a", "x86_64")

    /** Whether `name` is the APK for chip type `abi`: "Vinyl-Morph-1.2.3.arm64-v8a.apk"
     *  (0.7.7 itself was first published as "Vinyl-Morph-0.7.7-arm64-v8a.apk"). */
    private fun isFor(name: String, abi: String) = name.endsWith(".$abi.apk") || name.endsWith("-$abi.apk")

    /** The latest release's version and its APK, or null if it has none:
     *  the APK for this phone's chip type (`abis`, best first) if the release
     *  has one, else the one with all of them. */
    fun parse(json: String, abis: List<String> = emptyList()): Release? {
        val root = JSONObject(json)
        val version = root.optString("tag_name").removePrefix("v").takeIf { it.isNotBlank() } ?: return null
        val assets = root.optJSONArray("assets") ?: return null
        val apks = (0 until assets.length()).map { assets.getJSONObject(it) }.filter {
            val name = it.optString("name")
            name.endsWith(".apk") && !name.endsWith("-test-key.apk")
        }
        val chosen = abis.firstNotNullOfOrNull { abi ->
            apks.firstOrNull { isFor(it.optString("name"), abi) }
        } ?: apks.firstOrNull { apk -> SPLIT_ABIS.none { isFor(apk.optString("name"), it) } }
            ?: return null
        val digest = chosen.optString("digest").removePrefix("sha256:")
        return Release(version, chosen.optString("browser_download_url"),
            digest.takeIf { Regex("[0-9a-f]{64}").matches(it) })
    }

    /** "0.7.10" is newer than "0.7.9"; missing parts count as 0. */
    fun isNewer(candidate: String, current: String): Boolean {
        val a = numbers(candidate) ?: return false
        val b = numbers(current) ?: return false
        for (i in 0 until maxOf(a.size, b.size)) {
            val x = a.getOrElse(i) { 0 }
            val y = b.getOrElse(i) { 0 }
            if (x != y) return x > y
        }
        return false
    }

    private fun numbers(version: String): List<Int>? =
        version.split(".").map { it.toIntOrNull() ?: return null }
}
