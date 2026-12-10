package io.github.gshoe2006.vinylmorph

import android.app.Activity
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.os.Build
import android.provider.Settings
import android.widget.Toast
import androidx.core.net.toUri
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import kotlin.concurrent.thread

/**
 * Installs an update from inside the app: downloads the release's APK, checks
 * it against the SHA-256 GitHub publishes, and hands it to Android's package
 * installer, which asks the user to confirm. Android only installs it over
 * this app if it's signed with the same key.
 */
object Installer {
    fun install(activity: Activity, release: Release) {
        val pm = activity.packageManager
        if (!pm.canRequestPackageInstalls()) {
            // Once: let Vinyl-Morph install apps. Android shows its own switch.
            Toast.makeText(activity, R.string.update_allow, Toast.LENGTH_LONG).show()
            activity.startActivity(Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                "package:${activity.packageName}".toUri()))
            return
        }
        Toast.makeText(activity, activity.getString(R.string.update_downloading, release.version),
            Toast.LENGTH_SHORT).show()
        val app = activity.applicationContext
        thread(name = "update") {
            val error = try {
                val apk = download(app, release)
                try {
                    verify(apk, release.sha256)
                    commit(app, apk)
                } finally {
                    apk.delete()
                }
                null
            } catch (e: Exception) {
                e.message ?: e.javaClass.simpleName
            }
            if (error != null) {
                activity.runOnUiThread {
                    Toast.makeText(app, app.getString(R.string.update_failed, error), Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun download(context: Context, release: Release): File {
        val folder = File(context.cacheDir, "updates").apply { mkdirs() }
        val file = File(folder, "Vinyl-Morph-${release.version}.apk")
        var url = URL(release.apkUrl)
        repeat(5) {  // GitHub redirects the download to its file servers
            val conn = url.openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = false
            conn.connectTimeout = 10000
            conn.readTimeout = 60000
            try {
                when (conn.responseCode) {
                    in 300..399 -> url = URL(url, conn.getHeaderField("Location") ?: throw java.io.IOException("bad redirect"))
                    200 -> {
                        conn.inputStream.use { input -> file.outputStream().use { input.copyTo(it) } }
                        return file
                    }
                    else -> throw java.io.IOException("HTTP ${conn.responseCode}")
                }
            } finally {
                conn.disconnect()
            }
        }
        throw java.io.IOException("too many redirects")
    }

    /** Throws unless the file's SHA-256 is the one GitHub published. */
    fun verify(file: File, expected: String?) {
        if (expected.isNullOrBlank()) throw SecurityException("GitHub gave no checksum for the update")
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1 shl 16)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        if (!actual.equals(expected, ignoreCase = true)) throw SecurityException("the download doesn't match its checksum")
    }

    private fun commit(context: Context, apk: File) {
        val installer = context.packageManager.packageInstaller
        val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL)
        params.setAppPackageName(context.packageName)
        val id = installer.createSession(params)
        installer.openSession(id).use { session ->
            session.openWrite("base.apk", 0, apk.length()).use { out ->
                apk.inputStream().use { it.copyTo(out) }
                session.fsync(out)
            }
            val result = Intent(context, InstallResult::class.java)
            // Mutable: the installer adds the outcome to it.
            val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE
            session.commit(PendingIntent.getBroadcast(context, id, result, flags).intentSender)
        }
    }
}

/** The package installer's answer: ask the user to confirm, or say why it failed. */
class InstallResult : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        when (val status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)) {
            PackageInstaller.STATUS_PENDING_USER_ACTION -> {
                val confirm = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(Intent.EXTRA_INTENT, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION") intent.getParcelableExtra(Intent.EXTRA_INTENT)
                }
                confirm?.let { context.startActivity(it.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
            }
            PackageInstaller.STATUS_SUCCESS -> Unit  // Android restarts the app as the new version
            PackageInstaller.STATUS_FAILURE_ABORTED -> Unit  // the user said no
            else -> {
                val why = intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE) ?: "error $status"
                Toast.makeText(context, context.getString(R.string.update_failed, why), Toast.LENGTH_LONG).show()
            }
        }
    }
}
