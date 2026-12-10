package io.github.gshoe2006.vinylmorph

import android.app.AlertDialog
import android.content.Intent
import android.os.Bundle
import android.text.InputType
import android.util.TypedValue
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import org.json.JSONObject
import java.io.IOException
import kotlin.concurrent.thread

/** Finds the computer: by asking the network, from its QR code, or by
 *  its address. Reopens the last one used when the app starts. */
class MainActivity : ComponentActivity() {
    private lateinit var computers: Computers
    private lateinit var list: LinearLayout
    private lateinit var status: TextView
    private lateinit var spinner: ProgressBar
    private lateinit var searchAgain: Button
    private var found: List<Computer> = emptyList()
    private var searching = false
    private var connecting = false

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        computers = Computers(this)
        list = findViewById(R.id.computers)
        status = findViewById(R.id.status)
        spinner = findViewById(R.id.searching)
        searchAgain = findViewById(R.id.search_again)

        val root = findViewById<View>(R.id.root)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right, bottom = bars.bottom)
            insets
        }

        searchAgain.setOnClickListener { search() }
        findViewById<Button>(R.id.scan).setOnClickListener { scan() }
        findViewById<Button>(R.id.enter).setOnClickListener { askAddress() }

        showComputers()
        val last = computers.last()
        if (savedInstanceState == null && !intent.getBooleanExtra(EXTRA_CHOOSE, false) && last != null) {
            connect(last)
        } else {
            search()
            if (savedInstanceState == null) Updates.check(this)
        }
    }

    private fun search() {
        if (searching) return
        searching = true
        spinner.visibility = View.VISIBLE
        searchAgain.isEnabled = false
        if (!connecting) status.setText(R.string.searching)
        thread(name = "discovery") {
            val result = try {
                Discovery.search(this)
            } catch (e: Exception) {
                emptyList()
            }
            runOnUiThread {
                searching = false
                found = result
                spinner.visibility = View.INVISIBLE
                searchAgain.isEnabled = true
                showComputers()
                if (!connecting) {
                    status.visibility = if (result.isEmpty()) View.VISIBLE else View.GONE
                    if (result.isEmpty()) status.setText(R.string.none_found)
                }
            }
        }
    }

    /** The computers that answered, then the ones used before. */
    private fun showComputers() {
        list.removeAllViews()
        val last = computers.last()?.url
        // One row per address and port: a computer that answered replaces the
        // saved one (it may have turned encryption on or off since)
        val shown = LinkedHashMap<String, Computer>()
        found.forEach { shown[Addresses.key(it.url)] = it }
        computers.saved().forEach { shown.putIfAbsent(Addresses.key(it.url), it) }
        for (computer in shown.values) list.addView(row(computer, last != null && Addresses.key(computer.url) == Addresses.key(last)))
    }

    private fun row(computer: Computer, isLast: Boolean): View {
        val pad = dp(12)
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            minimumHeight = dp(56)
            setBackgroundResource(R.drawable.row)
            isClickable = true
            isFocusable = true
            setOnClickListener { connect(computer) }
        }
        box.addView(TextView(this).apply {
            text = computer.name
            setTextColor(getColor(R.color.text))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            paint.isFakeBoldText = true
        })
        val host = Addresses.host(computer.url)
        val detail = listOfNotNull(host.takeIf { it != computer.name },
                                   getString(R.string.last_used).takeIf { isLast }).joinToString(" · ")
        if (detail.isNotEmpty()) box.addView(TextView(this).apply {
            text = detail
            setTextColor(getColor(R.color.muted))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
        })
        val params = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        params.topMargin = dp(4)
        box.layoutParams = params
        return box
    }

    private fun scan() {
        val options = GmsBarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).build()
        GmsBarcodeScanning.getClient(this, options).startScan()
            .addOnSuccessListener { code ->
                val url = code.rawValue?.let { Addresses.normalize(it) }
                if (url == null) message(getString(R.string.not_an_address))
                else connect(Computer(nameFor(url), url))
            }
            .addOnFailureListener { message(getString(R.string.scanner_unavailable)) }
    }

    private fun askAddress() {
        val field = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            hint = "192.168.1.20:8765"
            isSingleLine = true
            imeOptions = EditorInfo.IME_ACTION_GO
            computers.last()?.let { setText(it.url.removePrefix("http://")) }
        }
        val frame = FrameLayout(this).apply {
            setPadding(dp(20), dp(4), dp(20), 0)
            addView(field)
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.address_title)
            .setMessage(R.string.address_hint)
            .setView(frame)
            .setPositiveButton(R.string.connect, null)
            .setNegativeButton(R.string.cancel, null)
            .create()
        val go = {
            val url = Addresses.normalize(field.text.toString())
            if (url == null) {
                field.error = getString(R.string.not_an_address_typed)
            } else {
                dialog.dismiss()
                connect(Computer(nameFor(url), url))
            }
        }
        field.setOnEditorActionListener { _, _, _ -> go(); true }
        dialog.setOnShowListener { dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener { go() } }
        dialog.show()
        field.requestFocus()
    }

    private fun nameFor(url: String) =
        computers.saved().firstOrNull { it.url == url }?.name ?: Addresses.host(url)

    /** Checks the computer serves the phone page, then opens it. Over HTTPS,
     *  asks before trusting a certificate the app hasn't seen. */
    private fun connect(computer: Computer) {
        if (connecting) return
        connecting = true
        status.visibility = View.VISIBLE
        status.text = getString(R.string.connecting, computer.name)
        val stored = computers.trusted(computer.url)
        val pinned = stored ?: computer.fingerprint
        thread(name = "connect") {
            val outcome: () -> Unit = try {
                val conn = Http.get(computer.url + "/api/session", pinned, 5000)
                val body = try {
                    conn.inputStream.use { it.readBytes().decodeToString() }
                } finally {
                    conn.disconnect()
                }
                val isPhonePage = try {
                    JSONObject(body).has("authorized")
                } catch (e: Exception) {
                    false
                }
                if (isPhonePage) {
                    { opened(computer, pinned) }
                } else {
                    { failed(getString(R.string.not_vinyl_morph, Addresses.host(computer.url))) }
                }
            } catch (e: UntrustedCertificate) {
                { askTrust(computer, stored, e.fingerprint) }
            } catch (e: IOException) {
                { failed(getString(R.string.cant_reach, Addresses.host(computer.url))) }
            }
            runOnUiThread {
                connecting = false
                outcome()
            }
        }
    }

    private fun opened(computer: Computer, pinned: String?) {
        if (Addresses.isHttps(computer.url) && pinned != null) computers.trust(computer.url, pinned)
        computers.remember(Computer(computer.name, computer.url))
        status.visibility = View.GONE
        showComputers()
        startActivity(Intent(this, PageActivity::class.java).putExtra(PageActivity.EXTRA_URL, computer.url))
    }

    private fun failed(text: String) {
        status.visibility = View.VISIBLE
        status.text = text
        if (found.isEmpty() && !searching) search()
    }

    private fun askTrust(computer: Computer, stored: String?, shown: String?) {
        status.visibility = View.GONE
        if (shown == null) return failed(getString(R.string.cant_reach, Addresses.host(computer.url)))
        val host = Addresses.host(computer.url)
        val changed = stored != null
        AlertDialog.Builder(this)
            .setTitle(if (changed) R.string.trust_changed_title else R.string.trust_title)
            .setMessage(getString(if (changed) R.string.trust_changed_message else R.string.trust_message, host))
            .setPositiveButton(R.string.trust) { _, _ ->
                computers.trust(computer.url, shown)
                connect(computer.copy(fingerprint = shown))
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun message(text: String) {
        status.visibility = View.VISIBLE
        status.text = text
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    companion object {
        /** Show the list instead of reopening the last computer. */
        const val EXTRA_CHOOSE = "choose"
    }
}
