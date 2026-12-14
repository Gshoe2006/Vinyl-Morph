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

    @Test
    fun keepsAToysModelBesideIt() {
        val dir = File(tmp.root, "results")
        val picture = Kept.add(dir, "vinyl-morph-9.png", byteArrayOf(1), now = 1000)
        assertEquals(null, Kept.model(picture))
        val model = Kept.addModel(dir, "vinyl-morph-9.png", byteArrayOf(4, 5))!!
        assertEquals("1000-vinyl-morph-9.glb", model.name)
        assertEquals(model, Kept.model(picture))
        assertEquals(1, Kept.list(dir).size)  // the model isn't a toy of its own
        // A toy that isn't kept has nowhere to keep a model
        assertEquals(null, Kept.addModel(dir, "vinyl-morph-10.png", byteArrayOf(1)))
        Kept.delete(picture)
        assertTrue(dir.listFiles().orEmpty().isEmpty())
    }

    @Test
    fun aToysModelGoesWithIt() {
        val dir = File(tmp.root, "results")
        Kept.add(dir, "toy-0.png", byteArrayOf(0), now = 1000)
        Kept.addModel(dir, "toy-0.png", byteArrayOf(9))
        for (i in 1..Kept.MAX) Kept.add(dir, "toy-$i.png", byteArrayOf(i.toByte()), now = 1000L + i)
        assertTrue(dir.listFiles().orEmpty().none { it.name.endsWith(".glb") })
    }
}
