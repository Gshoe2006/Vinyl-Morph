package io.github.gshoe2006.vinylmorph

import android.content.Context
import java.io.File

/**
 * The toys made from this phone, kept in the app's own storage. The
 * computer forgets its results when Vinyl-Morph closes; these stay, newest
 * first, up to [MAX] (the oldest go first).
 */
object Kept {
    const val MAX = 30

    fun dir(context: Context): File = File(context.filesDir, "results")

    fun list(context: Context): List<File> = list(dir(context))

    fun add(context: Context, name: String, bytes: ByteArray): File = add(dir(context), name, bytes)

    /** Newest first. */
    fun list(dir: File): List<File> =
        dir.listFiles { f -> f.isFile && f.name.endsWith(".png") }.orEmpty()
            .sortedWith(compareByDescending<File> { it.name.substringBefore('-').toLongOrNull() ?: 0L }.thenByDescending { it.name })

    /** Keeps `bytes` as "<when>-<name>", then lets go of the oldest past [MAX].
     *  The same result kept twice (the page asked again) is kept once. */
    fun add(dir: File, name: String, bytes: ByteArray, now: Long = System.currentTimeMillis()): File {
        dir.mkdirs()
        val safe = name.replace(Regex("""[^\w.\-]"""), "_").ifEmpty { "toy.png" }
        list(dir).firstOrNull { it.name.substringAfter('-') == safe && it.length() == bytes.size.toLong() }
            ?.let { return it }
        val file = File(dir, "$now-$safe")
        file.writeBytes(bytes)
        list(dir).drop(MAX).forEach { it.delete() }
        return file
    }
}
