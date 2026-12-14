package io.github.gshoe2006.vinylmorph

import android.webkit.JavascriptInterface

/** What the phone page can ask the app for, as window.VinylMorphApp. Calls
 *  arrive on a background thread; the page passes absolute URLs. */
class PageBridge(private val page: PageActivity) {
    @JavascriptInterface
    fun share(url: String, filename: String?) {
        if (page.isOwnUrl(url)) page.runOnUiThread { page.share(url, filename) }
    }

    @JavascriptInterface
    fun viewInRoom(url: String) {
        if (page.isOwnUrl(url)) page.runOnUiThread { page.viewInRoom(url) }
    }

    /** A finished toy (its PNG on the computer), to keep on the phone. */
    @JavascriptInterface
    fun keep(url: String, name: String) {
        if (page.isOwnUrl(url)) page.runOnUiThread { page.keep(url, name) }
    }

    /** A kept toy's 3D model (`url`, a .glb), kept beside its picture `name`. */
    @JavascriptInterface
    fun keepModel(url: String, name: String) {
        if (page.isOwnUrl(url)) page.runOnUiThread { page.keepModel(url, name) }
    }

    /** Photos are being morphed: keep the app running, with this text showing. */
    @JavascriptInterface
    fun busy(text: String) {
        page.runOnUiThread { page.busy(text) }
    }

    /** The morphing is over; `title` empty when there's nothing to say (cancelled). */
    @JavascriptInterface
    fun finished(title: String, text: String) {
        page.runOnUiThread { page.finished(title, text) }
    }

    /** Photos shared into the app, waiting for the page to take them. */
    @JavascriptInterface
    fun sharedCount(): Int = page.shared.size

    @JavascriptInterface
    fun sharedPhoto(index: Int): String? = page.shared.getOrNull(index)?.let { SharedPhotos.dataUrl(it) }

    @JavascriptInterface
    fun sharedTaken() {
        page.runOnUiThread { page.sharedTaken() }
    }
}
