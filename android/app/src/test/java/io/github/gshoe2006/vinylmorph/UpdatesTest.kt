package io.github.gshoe2006.vinylmorph

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UpdatesTest {
    @Test
    fun comparesVersionsByNumber() {
        assertTrue(Updates.isNewer("0.7.10", "0.7.9"))
        assertTrue(Updates.isNewer("0.8", "0.7.9"))
        assertTrue(Updates.isNewer("1.0.0", "0.9.9"))
        assertFalse(Updates.isNewer("0.7.0", "0.7"))
        assertFalse(Updates.isNewer("0.6.9", "0.7.0"))
        assertFalse(Updates.isNewer("0.7.1-beta", "0.7.0"))
    }

    @Test
    fun findsTheSignedApk() {
        val json = """{"tag_name":"v0.7.1","assets":[
            {"name":"vinyl-morph-0.7.1-1-any.pkg.tar.zst","browser_download_url":"https://x/pkg"},
            {"name":"Vinyl-Morph-0.7.1-test-key.apk","browser_download_url":"https://x/test"},
            {"name":"Vinyl-Morph-0.7.1.apk","browser_download_url":"https://x/apk"}]}"""
        assertEquals(Release("0.7.1", "https://x/apk"), Updates.parse(json))
    }

    @Test
    fun readsTheChecksumGitHubGives() {
        val hash = "ab".repeat(32)
        val json = """{"tag_name":"v0.7.3","assets":[
            {"name":"Vinyl-Morph-0.7.3.apk","browser_download_url":"https://x/apk","digest":"sha256:$hash"}]}"""
        assertEquals(Release("0.7.3", "https://x/apk", hash), Updates.parse(json))
        val bad = json.replace("sha256:$hash", "md5:1234")
        assertNull(Updates.parse(bad)!!.sha256)
    }

    @Test
    fun aReleaseWithoutAnApkIsIgnored() {
        assertNull(Updates.parse("""{"tag_name":"v0.6.6","assets":[{"name":"a.deb","browser_download_url":"u"}]}"""))
        assertNull(Updates.parse("""{"assets":[]}"""))
    }
}
