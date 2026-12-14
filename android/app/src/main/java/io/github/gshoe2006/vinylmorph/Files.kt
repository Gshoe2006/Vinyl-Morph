package io.github.gshoe2006.vinylmorph

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import androidx.core.net.toUri
import java.io.File

/** A file fetched from the computer. */
class Fetched(val name: String, val mime: String, val bytes: ByteArray)

/** A file saved on the phone: the folder, for the message, and where it is. */
class Saved(val folder: String, val uri: Uri, val mime: String)

object Files {
    /** Downloads `url` from the computer (with the page's cookie and the
     *  pinned certificate). Blocks. */
    fun fetch(url: String, pinned: String?, fallbackName: String?, fallbackMime: String?): Fetched {
        val conn = Http.get(url, pinned)
        try {
            if (conn.responseCode != 200) throw java.io.IOException("the computer answered ${conn.responseCode}")
            val bytes = conn.inputStream.use { it.readBytes() }
            val mime = conn.contentType?.substringBefore(';')?.trim()?.takeIf { it.isNotEmpty() }
                ?: fallbackMime ?: "application/octet-stream"
            val name = Http.fileName(conn.getHeaderField("Content-Disposition"))
                ?: fallbackName ?: url.toUri().lastPathSegment ?: "vinyl-morph"
            return Fetched(name, mime, bytes)
        } finally {
            conn.disconnect()
        }
    }

    /** Saves to the phone's Pictures, Movies or Download folder, in
     *  "Vinyl-Morph". */
    fun save(context: Context, file: Fetched): Saved =
        save(context, file.name, file.mime) { it.write(file.bytes) }

    /** The same, copying `source` without reading it all into memory (a video). */
    fun save(context: Context, source: File, name: String, mime: String): Saved =
        save(context, name, mime) { out -> source.inputStream().use { it.copyTo(out) } }

    private fun save(context: Context, name: String, mime: String, write: (java.io.OutputStream) -> Unit): Saved {
        val (collection, folder) = when {
            mime.startsWith("image/") ->
                MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_PICTURES
            mime.startsWith("video/") ->
                MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_MOVIES
            else ->
                MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY) to Environment.DIRECTORY_DOWNLOADS
        }
        val path = "$folder/Vinyl-Morph"
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, freeName(context, collection, path, name))
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, path)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val uri = resolver.insert(collection, values) ?: throw java.io.IOException("the phone refused a new file")
        try {
            resolver.openOutputStream(uri)!!.use(write)
            resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
        return Saved(path, uri, mime)
    }

    /** `name`, or "name (2).ext" and so on if the folder already has it.
     *  (Android would put the number after the extension of a 3D model.) */
    private fun freeName(context: Context, collection: Uri, path: String, name: String): String {
        val base = name.substringBeforeLast('.')
        val ext = name.substringAfterLast('.', "").let { if (it.isEmpty()) "" else ".$it" }
        var candidate = name
        var n = 2
        while (exists(context, collection, path, candidate) && n < 1000) {
            candidate = "$base ($n)$ext"
            n++
        }
        return candidate
    }

    private fun exists(context: Context, collection: Uri, path: String, name: String): Boolean =
        context.contentResolver.query(
            collection, arrayOf(MediaStore.MediaColumns._ID),
            "${MediaStore.MediaColumns.DISPLAY_NAME} = ? AND ${MediaStore.MediaColumns.RELATIVE_PATH} = ?",
            arrayOf(name, "$path/"), null,
        )?.use { it.count > 0 } ?: false

    /** A private copy other apps can be given, for sharing. */
    fun shareable(context: Context, file: Fetched): Uri {
        val dir = File(context.cacheDir, "shared").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }  // only the latest is needed
        val target = File(dir, file.name.replace(Regex("""[^\w.\-]"""), "_"))
        target.writeBytes(file.bytes)
        return FileProvider.getUriForFile(context, context.packageName + ".files", target)
    }

    /** Where the camera app writes a new photo. */
    fun cameraTarget(context: Context): Uri {
        val dir = File(context.cacheDir, "camera").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }
        val target = File(dir, "photo-${System.currentTimeMillis()}.jpg")
        return FileProvider.getUriForFile(context, context.packageName + ".files", target)
    }
}
