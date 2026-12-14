package io.github.gshoe2006.vinylmorph

import android.content.Context
import java.io.File

/**
 * Photos waiting for the computer: shared into the app while it couldn't be
 * reached, or chosen for later. They're kept in the app's own storage (not
 * the cache, which Android may clear) and handed to the page, like shared
 * photos, the next time a computer is found. The page deletes each one it
 * takes.
 */
object Waiting {
    fun dir(context: Context): File = File(context.filesDir, "waiting")

    fun paths(context: Context): List<String> = paths(dir(context))

    fun keep(context: Context, photos: List<String>): List<String> = keep(dir(context), photos)

    /** The waiting photos, oldest first. */
    fun paths(dir: File): List<String> =
        dir.listFiles { f -> f.isFile }.orEmpty().sortedBy { it.name }.map { it.path }

    /** Moves `photos` into `dir`, after the ones already there, up to
     *  SharedPhotos.MAX_PHOTOS in all. Returns the waiting photos. */
    fun keep(dir: File, photos: List<String>): List<String> {
        dir.mkdirs()
        var count = paths(dir).size
        val stamp = System.currentTimeMillis()
        for (path in photos) {
            val source = File(path)
            if (!source.isFile) continue
            if (count >= SharedPhotos.MAX_PHOTOS || source.parentFile == dir) {
                if (source.parentFile != dir) source.delete()
                continue
            }
            val ext = source.extension.ifEmpty { "jpg" }
            // Named by when it was kept and its place in the queue, so the oldest
            // sort first, and never the name of another one (whatever its extension)
            var n = count
            while (dir.listFiles { f -> f.name.startsWith("photo-$stamp-${"%03d".format(n)}.") }.orEmpty().isNotEmpty()) n++
            val target = File(dir, "photo-$stamp-${"%03d".format(n)}.$ext")
            if (!source.renameTo(target)) {
                source.copyTo(target, overwrite = true)
                source.delete()
            }
            count++
        }
        return paths(dir)
    }
}
