package io.github.gshoe2006.vinylmorph

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class WaitingTest {
    @get:Rule
    val tmp = TemporaryFolder()

    private fun photo(name: String, text: String = name): String =
        File(tmp.root, name).apply { writeText(text) }.path

    @Test
    fun keepsPhotosInOrderAndMovesThem() {
        val dir = File(tmp.root, "waiting")
        val a = photo("a.jpg", "first")
        val b = photo("b.png", "second")
        val kept = Waiting.keep(dir, listOf(a, b))
        assertEquals(2, kept.size)
        assertFalse(File(a).exists())
        assertEquals("first", File(kept[0]).readText())
        assertTrue(kept[1].endsWith(".png"))
        // More later go after them
        val later = Waiting.keep(dir, listOf(photo("c.jpg", "third")))
        assertEquals(listOf("first", "second", "third"), later.map { File(it).readText() })
    }

    @Test
    fun keepsNoMoreThanTheLimit() {
        val dir = File(tmp.root, "waiting")
        val many = (1..SharedPhotos.MAX_PHOTOS + 3).map { photo("p$it.jpg") }
        assertEquals(SharedPhotos.MAX_PHOTOS, Waiting.keep(dir, many).size)
        assertTrue(many.none { File(it).exists() })  // the extra ones aren't left lying around
    }

    @Test
    fun keepingAWaitingPhotoAgainChangesNothing() {
        val dir = File(tmp.root, "waiting")
        val kept = Waiting.keep(dir, listOf(photo("a.jpg")))
        assertEquals(kept, Waiting.keep(dir, kept))
        assertTrue(Waiting.paths(File(tmp.root, "none")).isEmpty())
    }
}
