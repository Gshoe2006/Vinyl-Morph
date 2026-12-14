package io.github.gshoe2006.vinylmorph

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder

/**
 * Keeps the app running while the computer morphs photos, so the page can
 * follow them (and send the next photo of a batch) after you switch to
 * another app; Android would otherwise pause it. It shows as an ongoing
 * "Morphing…" notification, and stops when the page says it's finished.
 */
class MorphService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        val text = intent?.getStringExtra(EXTRA_TEXT) ?: getString(R.string.notify_morphing)
        val notification = Notifications.progress(this, text, intent?.getStringExtra(EXTRA_URL))
        try {
            startForeground(Notifications.PROGRESS_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } catch (e: Exception) {
            // Android refused (the app wasn't in front): the page goes on while it can
            stopSelf()
        }
        return START_NOT_STICKY
    }

    companion object {
        private const val EXTRA_TEXT = "text"
        private const val EXTRA_URL = "url"
        private const val ACTION_STOP = "stop"

        /** Starts it, or changes its text. Call while the app is on screen. */
        fun busy(context: Context, text: String, url: String) {
            try {
                context.startForegroundService(Intent(context, MorphService::class.java)
                    .putExtra(EXTRA_TEXT, text).putExtra(EXTRA_URL, url))
            } catch (e: Exception) {
                // not allowed from the background: nothing to keep running then
            }
        }

        fun stop(context: Context) {
            try {
                context.startService(Intent(context, MorphService::class.java).setAction(ACTION_STOP))
            } catch (e: Exception) {
                // already stopped
            }
        }
    }
}

/** The app's notifications: "Morphing…" while it works, and when it's done. */
object Notifications {
    const val PROGRESS_ID = 1
    private const val DONE_ID = 2
    private const val PROGRESS = "progress"
    private const val DONE = "done"

    private fun channels(context: Context) {
        val manager = context.getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(
            PROGRESS, context.getString(R.string.notify_channel_progress), NotificationManager.IMPORTANCE_LOW))
        manager.createNotificationChannel(NotificationChannel(
            DONE, context.getString(R.string.notify_channel_done), NotificationManager.IMPORTANCE_DEFAULT))
    }

    /** Opens the page again, as it was (or anew, if Android closed it). */
    private fun openPage(context: Context, url: String?): PendingIntent {
        val intent = Intent(context, PageActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        if (url != null) intent.putExtra(PageActivity.EXTRA_URL, url)
        return PendingIntent.getActivity(context, 0, intent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
    }

    fun progress(context: Context, text: String, url: String?): Notification {
        channels(context)
        return Notification.Builder(context, PROGRESS)
            .setSmallIcon(R.mipmap.ic_launcher_monochrome)
            .setContentTitle(text)
            .setContentText(context.getString(R.string.notify_morphing_detail))
            .setProgress(0, 0, true)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openPage(context, url))
            .build()
    }

    /** Says the photos are done, unless notifications aren't allowed. */
    fun done(context: Context, title: String, text: String, url: String) {
        if (Build.VERSION.SDK_INT >= 33 &&
            context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) return
        channels(context)
        val notification = Notification.Builder(context, DONE)
            .setSmallIcon(R.mipmap.ic_launcher_monochrome)
            .setContentTitle(title)
            .setContentText(text)
            .setAutoCancel(true)
            .setContentIntent(openPage(context, url))
            .build()
        context.getSystemService(NotificationManager::class.java).notify(DONE_ID, notification)
    }

    fun clearDone(context: Context) {
        context.getSystemService(NotificationManager::class.java).cancel(DONE_ID)
    }
}
