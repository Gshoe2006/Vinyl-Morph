package io.github.gshoe2006.vinylmorph

import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.security.SecureRandom
import kotlin.concurrent.thread

/**
 * Hands one 3D model to Google's AR viewer from this phone, at
 * http://127.0.0.1:<port>/<random>.glb. With "Encrypt the connection" on, the
 * viewer can't fetch the model from the computer itself (it won't accept the
 * computer's own certificate), so the app fetches it with the pinned
 * certificate and serves it here. Only this phone can reach the address, and
 * the random name keeps other apps on it from guessing it.
 */
object LocalModel {
    private const val LIFETIME_MS = 10 * 60 * 1000L

    private var server: ServerSocket? = null
    private var path: String? = null
    private var bytes: ByteArray = ByteArray(0)
    private var expires = 0L

    /** Starts serving `model` (replacing any earlier one) and returns its address. */
    @Synchronized
    fun serve(model: ByteArray): String {
        val socket = server?.takeUnless { it.isClosed } ?: open()
        val token = ByteArray(16).also { SecureRandom().nextBytes(it) }.joinToString("") { "%02x".format(it) }
        path = "/$token.glb"
        bytes = model
        expires = System.currentTimeMillis() + LIFETIME_MS
        return "http://127.0.0.1:${socket.localPort}$path"
    }

    private fun open(): ServerSocket {
        val socket = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        socket.soTimeout = 60_000  // wake up now and then to notice it's expired
        server = socket
        thread(name = "ar-model", isDaemon = true) { accept(socket) }
        return socket
    }

    private fun accept(socket: ServerSocket) {
        while (!socket.isClosed) {
            val client = try {
                socket.accept()
            } catch (e: java.net.SocketTimeoutException) {
                if (expired()) stop(socket)
                continue
            } catch (e: Exception) {
                break
            }
            thread(name = "ar-model-client", isDaemon = true) { answer(client) }
        }
    }

    @Synchronized
    private fun expired() = System.currentTimeMillis() > expires

    @Synchronized
    private fun stop(socket: ServerSocket) {
        if (server === socket) {
            server = null
            path = null
            bytes = ByteArray(0)
        }
        socket.close()
    }

    private fun answer(client: Socket) {
        client.use {
            it.soTimeout = 15_000
            val request = BufferedReader(InputStreamReader(it.getInputStream(), Charsets.ISO_8859_1))
            val line = request.readLine() ?: return
            while (!request.readLine().isNullOrEmpty()) { /* skip the headers */ }
            val (method, target) = line.split(" ").let { parts ->
                if (parts.size < 2) return else parts[0] to parts[1].substringBefore('?')
            }
            val body = response(method, target)
            val out = it.getOutputStream()
            if (body == null) {
                out.write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray())
            } else {
                out.write(("HTTP/1.1 200 OK\r\nContent-Type: model/gltf-binary\r\n" +
                    "Content-Length: ${body.size}\r\nConnection: close\r\n\r\n").toByteArray())
                if (method == "GET") out.write(body)
            }
            out.flush()
        }
    }

    @Synchronized
    private fun response(method: String, target: String): ByteArray? =
        if ((method == "GET" || method == "HEAD") && target == path && !expired()) bytes else null
}
