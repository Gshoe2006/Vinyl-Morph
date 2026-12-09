package io.github.gshoe2006.vinylmorph

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AddressesTest {
    @Test
    fun typedAddressesGetTheSchemeAndPort() {
        assertEquals("http://192.168.1.20:8765", Addresses.normalize("192.168.1.20"))
        assertEquals("http://192.168.1.20:9000", Addresses.normalize(" 192.168.1.20:9000 "))
        assertEquals("http://desk.local:8765", Addresses.normalize("desk.local"))
    }

    @Test
    fun theDesktopsQrCodeIsKeptAsItIs() {
        assertEquals("http://192.168.50.175:8765", Addresses.normalize("http://192.168.50.175:8765"))
        assertEquals("https://192.168.50.175:8765", Addresses.normalize("https://192.168.50.175:8765/"))
        assertEquals("https://10.0.0.5:8765", Addresses.normalize("HTTPS://10.0.0.5:8765/api/jobs?x=1"))
    }

    @Test
    fun otherTextIsNotAnAddress() {
        assertNull(Addresses.normalize(""))
        assertNull(Addresses.normalize("hello there"))
        assertNull(Addresses.normalize("ftp://192.168.1.20"))
        assertNull(Addresses.normalize("WIFI:S:home;T:WPA;P:secret;;"))
        assertNull(Addresses.normalize("http://"))
    }

    @Test
    fun ipv6AddressesKeepTheirBrackets() {
        assertEquals("http://[fe80::1]:8765", Addresses.normalize("http://[fe80::1]"))
    }

    @Test
    fun certificatesAreKeptPerAddressAndPort() {
        assertEquals("192.168.1.20:8765", Addresses.key("https://192.168.1.20:8765"))
        assertEquals("192.168.1.20", Addresses.host("http://192.168.1.20:8765"))
    }

    @Test
    fun onlyTheComputersPageStaysInTheApp() {
        val page = "http://192.168.1.20:8765"
        assertTrue(Addresses.sameOrigin("http://192.168.1.20:8765/api/jobs/1/result", page))
        assertFalse(Addresses.sameOrigin("http://192.168.1.20:9999/", page))
        assertFalse(Addresses.sameOrigin("https://192.168.1.20:8765/", page))
        assertFalse(Addresses.sameOrigin("https://example.com/", page))
        assertFalse(Addresses.sameOrigin("not a url", page))
    }
}
