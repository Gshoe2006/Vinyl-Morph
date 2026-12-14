package io.github.gshoe2006.vinylmorph

import android.content.Context
import java.io.File

/**
 * The toys made from this phone, kept in the app's own storage. The
 * computer forgets its results when Vinyl-Morph closes; these stay, newest
 * first, up to [MAX] (the oldest go first). A toy's 3D model, once made, is
 * kept beside its picture ("<when>-<name>.glb"), for AR with the computer off.
 */
object Kept {
    const val MAX = 30

    fun dir(context: Context): File = File(context.filesDir, "results")

    fun list(context: Context): List<File> = list(dir(context))

    fun add(context: Context, name: String, bytes: ByteArray): File = add(dir(context), name, bytes)

    fun addModel(context: Context, name: String, bytes: ByteArray): File? = addModel(dir(context), name, bytes)

    /** Newest first. */
    fun list(dir: File): List<File> =
        dir.listFiles { f -> f.isFile && f.name.endsWith(".png") }.orEmpty()
            .sortedWith(compareByDescending<File> { it.name.substringBefore('-').toLongOrNull() ?: 0L }.thenByDescending { it.name })

    /** The toy's 3D model, if one was made. */
    fun model(picture: File): File? =
        File(picture.parentFile, picture.name.removeSuffix(".png") + ".glb").takeIf { it.isFile }

    fun delete(picture: File) {
        model(picture)?.delete()
        picture.delete()
    }

    private fun safe(name: String) = name.replace(Regex("""[^\w.\-]"""), "_").ifEmpty { "toy.png" }

    /** Keeps `bytes` as "<when>-<name>", then lets go of the oldest past [MAX].
     *  The same result kept twice (the page asked again) is kept once. */
    fun add(dir: File, name: String, bytes: ByteArray, now: Long = System.currentTimeMillis()): File {
        dir.mkdirs()
        val safe = safe(name)
        list(dir).firstOrNull { it.name.substringAfter('-') == safe && it.length() == bytes.size.toLong() }
            ?.let { return it }
        val file = File(dir, "$now-$safe")
        file.writeBytes(bytes)
        list(dir).drop(MAX).forEach { delete(it) }
        return file
    }

    /** Keeps the 3D model of the newest toy kept as `name` (its picture's name).
     *  Null if that toy isn't kept. The same model again changes nothing. */
    fun addModel(dir: File, name: String, bytes: ByteArray): File? {
        val picture = list(dir).firstOrNull { it.name.substringAfter('-') == safe(name) } ?: return null
        val file = File(dir, picture.name.removeSuffix(".png") + ".glb")
        if (file.isFile && file.length() == bytes.size.toLong()) return file
        file.writeBytes(bytes)
        return file
    }
}
