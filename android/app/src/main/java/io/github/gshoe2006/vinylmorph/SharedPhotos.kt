package io.github.gshoe2006.vinylmorph

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.util.Base64
import android.webkit.MimeTypeMap
import androidx.core.content.IntentCompat
import java.io.File

/**
 * Photos shared into the app from the gallery or camera (Share → Vinyl-Morph).
 * They're copied into the app's cache straight away, then handed to the phone
 * page, which morphs them like photos chosen there.
 */
object SharedPhotos {
    const val MAX_PHOTOS = 20
    private const val MAX_BYTES = 40L * 1024 * 1024

    fun isShare(intent: Intent?): Boolean =
        intent != null && (intent.action == Intent.ACTION_SEND || intent.action == Intent.ACTION_SEND_MULTIPLE) &&
            intent.type?.startsWith("image/") == true

    /** Copies the shared photos; returns their paths. Unreadable ones are skipped. */
    fun copy(context: Context, intent: Intent): List<String> {
        val uris: List<Uri> = if (intent.action == Intent.ACTION_SEND_MULTIPLE) {
            IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java).orEmpty()
        } else {
            listOfNotNull(IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java))
        }
        return copy(context, uris, intent.type, "shared")
    }

    /** Copies photos the app may read only for now (shared, or picked) into
     *  the cache folder `folder`, emptied first; returns their paths. */
    fun copy(context: Context, uris: List<Uri>, fallbackType: String?, folder: String): List<String> {
        val dir = File(context.cacheDir, folder)
        dir.deleteRecursively()  // photos copied earlier have been taken, or abandoned
        dir.mkdirs()
        val out = ArrayList<String>()
        for ((i, uri) in uris.take(MAX_PHOTOS).withIndex()) {
            val type = context.contentResolver.getType(uri) ?: fallbackType ?: "image/jpeg"
            if (!type.startsWith("image/")) continue
            val ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(type) ?: "jpg"
            val file = File(dir, "photo-${i + 1}.$ext")
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    file.outputStream().use { output ->
                        val buf = ByteArray(64 * 1024)
                        var total = 0L
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            total += n
                            if (total > MAX_BYTES) throw java.io.IOException("too big")
                            output.write(buf, 0, n)
                        }
                    }
                } ?: continue
                out.add(file.path)
            } catch (e: Exception) {
                file.delete()
            }
        }
        return out
    }

    /** The photo as a data: URL, for the page to turn back into a file. */
    fun dataUrl(path: String): String? {
        val file = File(path)
        if (!file.isFile) return null
        val type = MimeTypeMap.getSingleton().getMimeTypeFromExtension(file.extension) ?: "image/jpeg"
        return "data:$type;base64," + Base64.encodeToString(file.readBytes(), Base64.NO_WRAP)
    }
}
