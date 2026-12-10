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

    /** Broadcasts the question and collects answers for `listenMs`. If no
     *  answer comes within `sweepAfterMs`, also asks every address on this
     *  network in turn: many routers don't pass broadcasts from Wi-Fi to
     *  computers on a cable. Blocks: call it off the main thread. */
    fun search(context: Context, listenMs: Long = 3000, sweepAfterMs: Long = 800): List<Computer> {
        val found = LinkedHashMap<String, Computer>()
        val networks = localNetworks(context)
        DatagramSocket().use { socket ->
            socket.broadcast = true
            val targets = listOf(InetAddress.getByName("255.255.255.255")) +
                networks.map { (ip, bits) -> InetAddress.getByAddress(toBytes(broadcastOf(ip, bits))) }
            for (target in targets.distinct()) {
                repeat(2) {  // Wi-Fi drops broadcasts now and then
                    ask(socket, target)
                }
            }
            val start = System.currentTimeMillis()
            var swept = false
            val buffer = ByteArray(2048)
            while (true) {
                val now = System.currentTimeMillis()
                if (now - start >= listenMs) break
                if (!swept && found.isEmpty() && now - start >= sweepAfterMs) {
                    swept = true
                    for ((ip, bits) in networks) {
                        for (host in subnetHosts(ip, bits)) ask(socket, InetAddress.getByAddress(toBytes(host)))
                    }
                }
                val wait = if (swept || found.isNotEmpty()) listenMs - (now - start) else sweepAfterMs - (now - start)
                socket.soTimeout = wait.toInt().coerceAtLeast(1)
                val packet = DatagramPacket(buffer, buffer.size)
                try {
                    socket.receive(packet)
                } catch (e: SocketTimeoutException) {
                    continue
                }
                parse(String(packet.data, 0, packet.length))?.let { found.putIfAbsent(it.url, it) }
            }
        }
        return found.values.toList()
    }

    private fun ask(socket: DatagramSocket, target: InetAddress) {
        try {
            socket.send(DatagramPacket(QUESTION, QUESTION.size, target, PORT))
        } catch (e: Exception) {
            // that network doesn't allow it; the others might
        }
    }

    /** This phone's IPv4 addresses on the current network, with their prefix lengths. */
    private fun localNetworks(context: Context): List<Pair<Int, Int>> {
        val cm = context.getSystemService(ConnectivityManager::class.java)
        val links = cm?.getLinkProperties(cm.activeNetwork) ?: return emptyList()
        return links.linkAddresses.mapNotNull { link ->
            val address = link.address as? Inet4Address ?: return@mapNotNull null
            val bits = link.prefixLength
            if (bits !in 8..30) return@mapNotNull null
            address.address.fold(0) { acc, b -> (acc shl 8) or (b.toInt() and 0xff) } to bits
        }
    }

    fun broadcastOf(ip: Int, bits: Int): Int = ip or ((1 shl (32 - bits)) - 1)

    /** The other hosts' addresses on ip's network: none on a network larger
     *  than SWEEP_MAX_BITS allows (too many to ask). */
    fun subnetHosts(ip: Int, bits: Int): List<Int> {
        if (bits < SWEEP_MAX_BITS || bits > 30) return emptyList()
        val mask = -1 shl (32 - bits)
        val network = ip and mask
        val size = 1 shl (32 - bits)
        return (1 until size - 1).map { network or it }.filter { it != ip }
    }

    /** Networks up to a /22 (1022 hosts) are asked address by address. */
    const val SWEEP_MAX_BITS = 22

    fun toBytes(ip: Int): ByteArray = ByteArray(4) { i -> (ip shr (24 - 8 * i)).toByte() }
}
