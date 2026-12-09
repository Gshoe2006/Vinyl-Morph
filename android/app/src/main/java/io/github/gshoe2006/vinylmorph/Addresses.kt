package io.github.gshoe2006.vinylmorph

import java.net.URI

/** A computer serving the phone page. `fingerprint`: its HTTPS certificate's
 *  SHA-256 (hex) when it told us in its discovery answer. */
data class Computer(val name: String, val url: String, val fingerprint: String? = null)

/** Addresses as people type them or QR codes carry them. No Android classes,
 *  so they're tested on the computer. */
object Addresses {
    const val DEFAULT_PORT = 8765  // webui.DEFAULT_PORT

    /** "192.168.1.20", "192.168.1.20:8765" or a full URL, as
     *  "http://192.168.1.20:8765" (scheme, host and port only). Null if it
     *  isn't an address. */
    fun normalize(input: String): String? {
        var text = input.trim()
        if (text.isEmpty() || text.any { it.isWhitespace() }) return null
        if (!text.contains("://")) text = "http://$text"
        val uri = try {
            URI(text)
        } catch (e: Exception) {
            return null
        }
        val scheme = uri.scheme?.lowercase() ?: return null
        if (scheme != "http" && scheme != "https") return null
        val host = uri.host ?: return null
        val port = if (uri.port == -1) DEFAULT_PORT else uri.port
        if (port !in 1..65535) return null
        val shown = if (host.contains(':') && !host.startsWith("[")) "[$host]" else host  // IPv6
        return "$scheme://$shown:$port"
    }

    /** "host:port", the key a computer's trusted certificate is kept under. */
    fun key(url: String): String {
        val uri = URI(url)
        return "${uri.host}:${uri.port}"
    }

    fun host(url: String): String = URI(url).host ?: url

    fun isHttps(url: String): Boolean = url.startsWith("https://")

    /** Whether `url` is on the computer's page (same scheme, host and port). */
    fun sameOrigin(url: String, page: String): Boolean {
        val a = try { URI(url) } catch (e: Exception) { return false }
        val b = URI(page)
        fun port(u: URI) = if (u.port != -1) u.port else if (u.scheme == "https") 443 else 80
        return a.scheme == b.scheme && a.host == b.host && port(a) == port(b)
    }
}
