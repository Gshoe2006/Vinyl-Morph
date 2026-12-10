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
