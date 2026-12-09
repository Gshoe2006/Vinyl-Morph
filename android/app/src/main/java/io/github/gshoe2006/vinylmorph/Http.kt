package io.github.gshoe2006.vinylmorph

import android.annotation.SuppressLint
import android.webkit.CookieManager
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager

/** SHA-256 of a certificate (hex), as the desktop's discovery answer gives it. */
fun fingerprint(cert: X509Certificate): String =
    MessageDigest.getInstance("SHA-256").digest(cert.encoded).joinToString("") { "%02x".format(it) }

/** Thrown when an HTTPS computer's certificate isn't the trusted one.
 *  `fingerprint`: the certificate it showed, for the trust dialog. */
class UntrustedCertificate(val fingerprint: String?) : Exception("untrusted certificate")

/** Accepts exactly one certificate: the computer's own, self-signed, so
 *  Android's usual checks can't apply. Remembers the one it was shown. */
@SuppressLint("CustomX509TrustManager")
private class PinnedTrust(private val expected: String?) : X509TrustManager {
    var seen: String? = null

    override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
        val shown = fingerprint(chain[0])
        seen = shown
        if (expected == null || !shown.equals(expected, ignoreCase = true)) {
            throw CertificateException("not the computer's certificate")
        }
    }

    override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) {
        throw CertificateException("not a server")
    }

    override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
}

object Http {
    /** GETs `url` from the computer, with the page's session cookie. Over HTTPS
     *  only the certificate `pinned` is accepted; otherwise it throws
     *  UntrustedCertificate with the one the computer showed. */
    @SuppressLint("BadHostnameVerifier")
    fun get(url: String, pinned: String?, timeoutMs: Int = 8000): HttpURLConnection {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.connectTimeout = timeoutMs
        conn.readTimeout = 60000
        CookieManager.getInstance().getCookie(url)?.let { conn.setRequestProperty("Cookie", it) }
        if (conn !is HttpsURLConnection) {
            conn.connect()
            return conn
        }
        val trust = PinnedTrust(pinned)
        conn.sslSocketFactory = SSLContext.getInstance("TLS").apply { init(null, arrayOf(trust), null) }.socketFactory
        // The certificate is pinned, which is stricter than checking its name
        // (it's made for the computer's address, which can change).
        conn.hostnameVerifier = javax.net.ssl.HostnameVerifier { _, _ -> true }
        try {
            conn.connect()
        } catch (e: javax.net.ssl.SSLException) {
            if (trust.seen != null && !trust.seen.equals(pinned, ignoreCase = true)) {
                throw UntrustedCertificate(trust.seen)
            }
            throw e
        }
        return conn
    }

    /** The file name in a Content-Disposition header, if any. */
    fun fileName(disposition: String?): String? =
        disposition?.let { Regex("""filename="?([^";]+)"?""").find(it)?.groupValues?.get(1) }
            ?.substringAfterLast('/')?.takeIf { it.isNotBlank() }
}
