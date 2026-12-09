package io.github.gshoe2006.vinylmorph

import android.content.Context
import android.net.ConnectivityManager
import org.json.JSONObject
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.Inet4Address
import java.net.InetAddress
import java.net.SocketTimeoutException

/** Asks the network who serves Vinyl-Morph's phone page. The desktop app
 *  answers on UDP port 8766 (webui.DISCOVERY_PORT) with its name, address and
 *  certificate fingerprint. */
object Discovery {
    const val PORT = 8766
    private val QUESTION = "VINYL-MORPH?".toByteArray()

    /** Parses one answer; null if it isn't Vinyl-Morph's. */
    fun parse(answer: String): Computer? = try {
        val o = JSONObject(answer)
        val url = Addresses.normalize(o.optString("url"))
        if (o.optString("app") != "vinyl-morph" || url == null) null
        else Computer(
            o.optString("name").ifBlank { Addresses.host(url) },
            url,
            o.optString("fingerprint").takeIf { it.isNotBlank() && it != "null" },
        )
    } catch (e: Exception) {
        null
    }

    /** Broadcasts the question and collects answers for `listenMs`. Blocks:
     *  call it off the main thread. */
    fun search(context: Context, listenMs: Long = 2500): List<Computer> {
        val found = LinkedHashMap<String, Computer>()
        DatagramSocket().use { socket ->
            socket.broadcast = true
            for (target in broadcastAddresses(context)) {
                repeat(2) {  // Wi-Fi drops broadcasts now and then
                    try {
                        socket.send(DatagramPacket(QUESTION, QUESTION.size, target, PORT))
                    } catch (e: Exception) {
                        // that network doesn't allow it; the others might
                    }
                }
            }
            val end = System.currentTimeMillis() + listenMs
            val buffer = ByteArray(2048)
            while (true) {
                val left = end - System.currentTimeMillis()
                if (left <= 0) break
                socket.soTimeout = left.toInt().coerceAtLeast(1)
                val packet = DatagramPacket(buffer, buffer.size)
                try {
                    socket.receive(packet)
                } catch (e: SocketTimeoutException) {
                    break
                }
                parse(String(packet.data, 0, packet.length))?.let { found.putIfAbsent(it.url, it) }
            }
        }
        return found.values.toList()
    }

    /** 255.255.255.255 plus the current network's own broadcast address
     *  (some routers only pass that one on). */
    private fun broadcastAddresses(context: Context): List<InetAddress> {
        val result = mutableListOf(InetAddress.getByName("255.255.255.255"))
        val cm = context.getSystemService(ConnectivityManager::class.java)
        val links = cm?.getLinkProperties(cm.activeNetwork)
        links?.linkAddresses?.forEach { link ->
            val address = link.address as? Inet4Address ?: return@forEach
            val bits = link.prefixLength
            if (bits !in 8..30) return@forEach
            val ip = address.address.fold(0) { acc, b -> (acc shl 8) or (b.toInt() and 0xff) }
            val broadcast = ip or ((1 shl (32 - bits)) - 1)
            val bytes = ByteArray(4) { i -> (broadcast shr (24 - 8 * i)).toByte() }
            result.add(InetAddress.getByAddress(bytes))
        }
        return result.distinct()
    }
}
