package io.github.gshoe2006.vinylmorph

import android.app.Activity
import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import androidx.core.content.edit
import androidx.core.net.toUri
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/** A release on GitHub with an APK attached. */
data class Release(val version: String, val apkUrl: String)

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
                parse(fetch())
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

    private fun offer(activity: Activity, release: Release, prefs: android.content.SharedPreferences) {
        AlertDialog.Builder(activity)
            .setTitle(activity.getString(R.string.update_title, release.version))
            .setMessage(R.string.update_message)
            .setPositiveButton(R.string.update_download) { _, _ ->
                try {
                    activity.startActivity(Intent(Intent.ACTION_VIEW, release.apkUrl.toUri()))
                } catch (e: ActivityNotFoundException) {
                    // no browser
                }
            }
            .setNeutralButton(R.string.update_skip) { _, _ -> prefs.edit { putString("skipped", release.version) } }
            .setNegativeButton(R.string.update_later, null)
            .show()
    }

    /** The latest release's version and its APK, or null if it has none. */
    fun parse(json: String): Release? {
        val root = JSONObject(json)
        val version = root.optString("tag_name").removePrefix("v").takeIf { it.isNotBlank() } ?: return null
        val assets = root.optJSONArray("assets") ?: return null
        for (i in 0 until assets.length()) {
            val asset = assets.getJSONObject(i)
            val name = asset.optString("name")
            if (name.endsWith(".apk") && !name.endsWith("-test-key.apk")) {
                return Release(version, asset.optString("browser_download_url"))
            }
        }
        return null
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
