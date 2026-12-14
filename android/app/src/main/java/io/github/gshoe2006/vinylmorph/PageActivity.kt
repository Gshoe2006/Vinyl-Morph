package io.github.gshoe2006.vinylmorph

import android.Manifest
import android.annotation.SuppressLint
import android.app.AlertDialog
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.net.http.SslError
import android.os.Build
import android.os.Bundle
import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.SslErrorHandler
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.edit
import androidx.core.net.toUri
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import kotlin.concurrent.thread

/** The computer's phone page, with the camera, saving, sharing and AR
 *  handled by Android. */
class PageActivity : ComponentActivity() {
    private lateinit var computers: Computers
    private lateinit var web: WebView
    private lateinit var base: String
    private var pendingFiles: ValueCallback<Array<Uri>>? = null
    private var cameraUri: Uri? = null
    private var lostShown = false

    private val takePicture = registerForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        deliver(if (ok) cameraUri else null)
    }
    private val pickPhoto = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        deliver(uri)
    }
    /** Asked the first time photos are morphed: for "your toy is ready". */
    private val askNotifications = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }
    /** Whether the page is on screen: then a finished morph needs no notification. */
    private var onScreen = false

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        computers = Computers(this)
        base = intent.getStringExtra(EXTRA_URL) ?: return finish()
        if (savedInstanceState == null) shared = intent.getStringArrayListExtra(EXTRA_SHARED).orEmpty()
        // A page opened in a task of its own (photos shared in) replaces the
        // one already open, so Recents doesn't fill up with pages.
        if (intent.flags and Intent.FLAG_ACTIVITY_MULTIPLE_TASK != 0) {
            current?.get()?.takeIf { it !== this && !it.isFinishing }?.finishAndRemoveTask()
        }
        current = java.lang.ref.WeakReference(this)

        val frame = FrameLayout(this)
        frame.setBackgroundColor(getColor(R.color.background))
        web = WebView(this)
        frame.addView(web, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        setContentView(frame)
        ViewCompat.setOnApplyWindowInsetsListener(frame) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right, bottom = bars.bottom)
            WindowInsetsCompat.CONSUMED
        }

        CookieManager.getInstance().setAcceptCookie(true)
        web.settings.javaScriptEnabled = true
        web.settings.domStorageEnabled = true
        web.settings.allowFileAccess = false
        web.settings.allowContentAccess = false
        web.setBackgroundColor(getColor(R.color.background))
        web.addJavascriptInterface(PageBridge(this), "VinylMorphApp")
        web.webViewClient = Client()
        web.webChromeClient = Chrome()
        web.setDownloadListener { url, _, disposition, mime, _ -> download(url, disposition, mime) }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (web.canGoBack()) web.goBack() else finish()
            }
        })

        if (savedInstanceState == null || !restore(savedInstanceState)) web.loadUrl(base)
        if (savedInstanceState == null) Updates.check(this)
    }

    private fun restore(state: Bundle): Boolean = web.restoreState(state) != null

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        web.saveState(outState)
    }

    override fun onResume() {
        super.onResume()
        onScreen = true
        Notifications.clearDone(this)
        web.onResume()
        val opened = viewerOpenedAt
        viewerOpenedAt = 0L
        if (opened > 0 && System.currentTimeMillis() - opened < VIEWER_GAVE_UP_MS) {
            // Back from Google's AR viewer at once: it closed itself (on some
            // phones it does until the Google app is updated), with no message.
            AlertDialog.Builder(this)
                .setTitle(R.string.ar_closed_title)
                .setMessage(R.string.ar_closed)
                .setPositiveButton(android.R.string.ok, null)
                .show()
        }
        checkStillThere()
        Updates.resumePending(this)
    }

    /** The computer may have gone to sleep or closed while the app was in the
     *  background. The page's own requests fail quietly then, so ask it. */
    private fun checkStillThere() {
        if (lostShown) return
        val url = base.trimEnd('/') + "/api/session"
        thread(name = "ping") {
            val reachable = try {
                Http.get(url, pinned(), timeoutMs = 4000).let { conn ->
                    conn.responseCode.also { conn.disconnect() }
                }
                true
            } catch (e: UntrustedCertificate) {
                true  // it's there; loading the page shows the certificate dialog
            } catch (e: Exception) {
                false
            }
            if (!reachable) runOnUiThread { lost() }
        }
    }

    override fun onPause() {
        onScreen = false
        web.onPause()
        CookieManager.getInstance().flush()  // keep the PIN session if Android closes the app
        super.onPause()
    }

    override fun onDestroy() {
        if (isFinishing) MorphService.stop(this)
        pendingFiles?.onReceiveValue(null)
        pendingFiles = null
        if (::web.isInitialized) web.destroy()
        super.onDestroy()
    }

    /** When Google's AR viewer was opened, until the page is back. */
    private var viewerOpenedAt = 0L

    fun isOwnUrl(url: String) = Addresses.sameOrigin(url, base)

    /** Paths of photos shared into the app, until the page takes them. Read
     *  from the page's thread, so replaced rather than changed. */
    @Volatile var shared: List<String> = emptyList()
        private set

    fun sharedTaken() {
        shared.forEach { java.io.File(it).delete() }
        shared = emptyList()
    }

    private fun pinned() = computers.trusted(base)

    // Morphing in the background ------------------------------------------

    fun busy(text: String) {
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            val prefs = getSharedPreferences("app", MODE_PRIVATE)
            if (!prefs.getBoolean("asked_notifications", false)) {
                prefs.edit { putBoolean("asked_notifications", true) }
                askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        MorphService.busy(this, text, base)
    }

    /** Keeps a copy of a finished toy, so it stays after the computer forgets it. */
    fun keep(url: String, name: String) {
        thread(name = "keep") {
            try {
                Kept.add(this, name, Files.fetch(url, pinned(), name, "image/png").bytes)
            } catch (e: Exception) {
                // the page still has it; nothing to tell
            }
        }
    }

    fun keepModel(url: String, name: String) {
        thread(name = "keep-model") {
            try {
                Kept.addModel(this, name, Files.fetch(url, pinned(), "model.glb", OpenWith.GLB).bytes)
            } catch (e: Exception) {
                // the page still has it
            }
        }
    }

    fun finished(title: String, text: String) {
        MorphService.stop(this)
        if (title.isNotEmpty() && !onScreen) Notifications.done(this, title, text, base)
    }

    // Saving and sharing ---------------------------------------------------

    private fun download(url: String, disposition: String?, mime: String?) {
        if (!isOwnUrl(url)) return
        Toast.makeText(this, R.string.saving, Toast.LENGTH_SHORT).show()
        thread(name = "save") {
            try {
                val file = Files.fetch(url, pinned(), Http.fileName(disposition), mime)
                val saved = Files.save(this, file)
                runOnUiThread {
                    if (file.mime.startsWith("model/")) savedModel(saved) else
                        Toast.makeText(this, getString(R.string.saved_to, saved.folder), Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                val text = getString(R.string.save_failed, e.message ?: e.javaClass.simpleName)
                runOnUiThread { Toast.makeText(this, text, Toast.LENGTH_LONG).show() }
            }
        }
    }

    /** A saved 3D model can be opened in another app straight away. */
    private fun savedModel(saved: Saved) {
        if (isFinishing) return
        AlertDialog.Builder(this)
            .setMessage(getString(R.string.saved_to, saved.folder))
            .setPositiveButton(R.string.open) { _, _ -> OpenWith.view(this, saved.uri, saved.mime) }
            .setNegativeButton(android.R.string.ok, null)
            .show()
    }

    fun share(url: String, filename: String?) {
        thread(name = "share") {
            try {
                val file = Files.fetch(url, pinned(), filename, null)
                val uri = Files.shareable(this, file)
                runOnUiThread {
                    val send = Intent(Intent.ACTION_SEND)
                        .setType(file.mime)
                        .putExtra(Intent.EXTRA_STREAM, uri)
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    startActivity(Intent.createChooser(send, null))
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, getString(R.string.share_failed, e.message ?: e.javaClass.simpleName),
                        Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    /** Shows the model in your room: in the app's own AR viewer where the
     *  phone has ARCore, else in Google's viewer. The app fetches the model
     *  itself, with the page's login and the pinned certificate. */
    fun viewInRoom(url: String) {
        Toast.makeText(this, R.string.ar_preparing, Toast.LENGTH_SHORT).show()
        thread(name = "ar") {
            try {
                val model = Files.fetch(url, pinned(), "model.glb", OpenWith.GLB)
                if (ArActivity.supported(this)) {
                    val file = OpenWith.cacheFile(this).apply { writeBytes(model.bytes) }
                    runOnUiThread { ArActivity.open(this, file) }
                } else {
                    // Google's viewer fetches the model itself. Over HTTPS it would
                    // refuse the computer's own certificate, so serve it from here.
                    val link = if (Addresses.isHttps(url)) LocalModel.serve(model.bytes) else url
                    runOnUiThread { openViewer(link) }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, getString(R.string.ar_failed, e.message ?: e.javaClass.simpleName),
                        Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun openViewer(url: String) {
        val viewer = "https://arvr.google.com/scene-viewer/1.0".toUri().buildUpon()
            .appendQueryParameter("file", url)
            .appendQueryParameter("mode", "ar_preferred")
            .appendQueryParameter("title", getString(R.string.app_name))
            .build()
        for (app in listOf("com.google.android.googlequicksearchbox", "com.google.ar.core")) {
            try {
                startActivity(Intent(Intent.ACTION_VIEW, viewer).setPackage(app))
                viewerOpenedAt = System.currentTimeMillis()
                return
            } catch (e: ActivityNotFoundException) {
                // try the other
            }
        }
        Toast.makeText(this, R.string.no_ar, Toast.LENGTH_LONG).show()
    }

    // Photos ---------------------------------------------------------------

    private fun choosePhoto(callback: ValueCallback<Array<Uri>>) {
        pendingFiles?.onReceiveValue(null)
        pendingFiles = callback
        if (!packageManager.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY)) return pickFromGallery()
        AlertDialog.Builder(this)
            .setTitle(R.string.photo_title)
            .setItems(arrayOf(getString(R.string.take_photo), getString(R.string.choose_photo))) { _, which ->
                if (which == 0) takePhoto() else pickFromGallery()
            }
            .setOnCancelListener { deliver(null) }
            .show()
    }

    private fun takePhoto() {
        val target = Files.cameraTarget(this)
        cameraUri = target
        try {
            takePicture.launch(target)
        } catch (e: ActivityNotFoundException) {
            pickFromGallery()
        }
    }

    private fun pickFromGallery() {
        pickPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    private fun deliver(uri: Uri?) {
        pendingFiles?.onReceiveValue(uri?.let { arrayOf(it) })
        pendingFiles = null
    }

    // Connection -----------------------------------------------------------

    private fun lost() {
        if (lostShown || isFinishing) return
        lostShown = true
        AlertDialog.Builder(this)
            .setTitle(R.string.lost_title)
            .setMessage(getString(R.string.lost_message, Addresses.host(base)))
            .setCancelable(false)
            .setPositiveButton(R.string.retry) { _, _ ->
                lostShown = false
                web.loadUrl(base)
            }
            .setNegativeButton(R.string.other_computer) { _, _ -> chooseAnother() }
            .show()
    }

    private fun chooseAnother() {
        startActivity(Intent(this, MainActivity::class.java)
            .putExtra(MainActivity.EXTRA_CHOOSE, true)
            .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP))
        finish()
    }

    private fun certificateChanged(shown: String) {
        AlertDialog.Builder(this)
            .setTitle(R.string.trust_changed_title)
            .setMessage(getString(R.string.trust_changed_message, Addresses.host(base)))
            .setCancelable(false)
            .setPositiveButton(R.string.trust) { _, _ ->
                computers.trust(base, shown)
                web.loadUrl(base)
            }
            .setNegativeButton(R.string.other_computer) { _, _ -> chooseAnother() }
            .show()
    }

    private inner class Client : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            val url = request.url.toString()
            if (isOwnUrl(url)) return false
            // Anything else (a help link) opens in the browser, outside the app
            try {
                startActivity(Intent(Intent.ACTION_VIEW, request.url))
            } catch (e: ActivityNotFoundException) {
                // nothing can open it
            }
            return true
        }

        override fun onPageStarted(view: WebView, url: String, favicon: Bitmap?) {
            lostShown = false
        }

        override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
            if (request.isForMainFrame) lost()
        }

        /** The computer's certificate is self-signed: accept it only if it's
         *  the one trusted when connecting. */
        @SuppressLint("WebViewClientOnReceivedSslError")
        override fun onReceivedSslError(view: WebView, handler: SslErrorHandler, error: SslError) {
            val shown = error.certificate.x509Certificate?.let { fingerprint(it) }
            val trusted = pinned()
            if (shown != null && trusted != null && isOwnUrl(error.url) && shown.equals(trusted, ignoreCase = true)) {
                handler.proceed()
            } else {
                handler.cancel()
                if (shown != null && isOwnUrl(error.url)) certificateChanged(shown)
            }
        }
    }

    private inner class Chrome : WebChromeClient() {
        override fun onShowFileChooser(view: WebView, callback: ValueCallback<Array<Uri>>,
                                       params: FileChooserParams): Boolean {
            choosePhoto(callback)
            return true
        }
    }

    companion object {
        /** The page open most recently. */
        private var current: java.lang.ref.WeakReference<PageActivity>? = null
        const val EXTRA_URL = "url"
        /** Back from the AR viewer sooner than this: it closed itself. */
        private const val VIEWER_GAVE_UP_MS = 2500L
        const val EXTRA_SHARED = "shared"
    }
}
