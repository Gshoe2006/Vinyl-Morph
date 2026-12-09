package io.github.gshoe2006.vinylmorph

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class DiscoveryTest {
    @Test
    fun readsTheDesktopsAnswer() {
        // As webui.PhoneServer.discovery_answer() sends it
        val c = Discovery.parse("""{"app": "vinyl-morph", "name": "cachyos", "url": "https://192.168.50.175:8765", "fingerprint": "ab12"}""")
        assertEquals(Computer("cachyos", "https://192.168.50.175:8765", "ab12"), c)
    }

    @Test
    fun plainHttpHasNoFingerprint() {
        val c = Discovery.parse("""{"app": "vinyl-morph", "name": "desk", "url": "http://10.0.0.2:8765", "fingerprint": null}""")
        assertEquals(Computer("desk", "http://10.0.0.2:8765", null), c)
    }

    @Test
    fun otherAnswersAreIgnored() {
        assertNull(Discovery.parse("""{"app": "something-else", "url": "http://10.0.0.2:8765"}"""))
        assertNull(Discovery.parse("""{"app": "vinyl-morph", "url": "nonsense here"}"""))
        assertNull(Discovery.parse("not json"))
    }

    @Test
    fun aMissingNameShowsTheAddress() {
        assertEquals("10.0.0.2", Discovery.parse("""{"app": "vinyl-morph", "url": "http://10.0.0.2:8765"}""")?.name)
    }

    @Test
    fun fileNamesComeFromTheDownloadHeader() {
        assertEquals("vinyl-morph-42.png", Http.fileName("attachment; filename=\"vinyl-morph-42.png\""))
        assertEquals("a.glb", Http.fileName("inline; filename=a.glb"))
        assertNull(Http.fileName(null))
    }
}
