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

    private fun ip(a: Int, b: Int, c: Int, d: Int) = (a shl 24) or (b shl 16) or (c shl 8) or d

    @Test
    fun theNetworksBroadcastAddress() {
        assertEquals(ip(192, 168, 50, 255), Discovery.broadcastOf(ip(192, 168, 50, 146), 24))
        assertEquals(ip(10, 0, 3, 255), Discovery.broadcastOf(ip(10, 0, 1, 7), 22))
    }

    @Test
    fun aSmallNetworkIsAskedAddressByAddress() {
        // Routers often drop broadcasts from Wi-Fi to a computer on a cable.
        val hosts = Discovery.subnetHosts(ip(192, 168, 50, 146), 24)
        assertEquals(253, hosts.size)  // .1 to .254, without this phone
        assertEquals(ip(192, 168, 50, 1), hosts.first())
        assertEquals(ip(192, 168, 50, 254), hosts.last())
        assert(ip(192, 168, 50, 175) in hosts && ip(192, 168, 50, 146) !in hosts)
        assertEquals(1021, Discovery.subnetHosts(ip(10, 0, 1, 7), 22).size)
    }

    @Test
    fun aLargeNetworkIsNot() {
        assertEquals(emptyList<Int>(), Discovery.subnetHosts(ip(10, 1, 2, 3), 16))
    }

    @Test
    fun addressesAsBytes() {
        assertEquals(listOf(192, 168, 50, 175), Discovery.toBytes(ip(192, 168, 50, 175)).map { it.toInt() and 0xff })
    }
}
