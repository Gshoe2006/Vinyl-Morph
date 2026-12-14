package io.github.gshoe2006.vinylmorph

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class KeptTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun keepsNewestFirst() {
        val dir = File(tmp.root, "results")
        Kept.add(dir, "vinyl-morph-1.png", byteArrayOf(1), now = 1000)
        Kept.add(dir, "vinyl-morph-2.png", byteArrayOf(2), now = 2000)
        assertEquals(listOf("2000-vinyl-morph-2.png", "1000-vinyl-morph-1.png"), Kept.list(dir).map { it.name })
    }

    @Test
    fun keepsTheSameResultOnce() {
        val dir = File(tmp.root, "results")
        val first = Kept.add(dir, "vinyl-morph-7.png", byteArrayOf(1, 2, 3), now = 1000)
        val again = Kept.add(dir, "vinyl-morph-7.png", byteArrayOf(1, 2, 3), now = 2000)
        assertEquals(first, again)
        assertEquals(1, Kept.list(dir).size)
    }

    @Test
    fun letsGoOfTheOldest() {
        val dir = File(tmp.root, "results")
        for (i in 1..Kept.MAX + 5) Kept.add(dir, "toy-$i.png", byteArrayOf(i.toByte()), now = 1000L + i)
        val names = Kept.list(dir).map { it.name }
        assertEquals(Kept.MAX, names.size)
        assertEquals("${1000 + Kept.MAX + 5}-toy-${Kept.MAX + 5}.png", names.first())
        assertTrue(names.none { it.endsWith("-toy-1.png") })
    }

    @Test
    fun oddNamesAreMadeSafe() {
        val dir = File(tmp.root, "results")
        val file = Kept.add(dir, "../a b.png", byteArrayOf(1), now = 5)
        assertEquals(dir, file.parentFile)
        assertEquals("5-.._a_b.png", file.name)
    }
}
