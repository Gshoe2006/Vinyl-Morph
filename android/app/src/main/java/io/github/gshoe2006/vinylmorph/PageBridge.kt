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
}
