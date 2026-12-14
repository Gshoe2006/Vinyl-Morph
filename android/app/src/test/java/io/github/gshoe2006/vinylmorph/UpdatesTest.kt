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
    fun picksTheApkForThisPhonesChip() {
        val json = """{"tag_name":"v0.7.7","assets":[
            {"name":"Vinyl-Morph-0.7.7.apk","browser_download_url":"https://x/all"},
            {"name":"Vinyl-Morph-0.7.7-arm64-v8a.apk","browser_download_url":"https://x/arm64"},
            {"name":"Vinyl-Morph-0.7.7-armeabi-v7a.apk","browser_download_url":"https://x/arm32"},
            {"name":"Vinyl-Morph-0.7.7-x86_64.apk","browser_download_url":"https://x/x86_64"}]}"""
        assertEquals("https://x/arm64", Updates.parse(json, listOf("arm64-v8a", "armeabi-v7a"))!!.apkUrl)
        assertEquals("https://x/arm32", Updates.parse(json, listOf("armeabi-v7a"))!!.apkUrl)
        // No APK for its chip type, or not known: the one with all of them
        assertEquals("https://x/all", Updates.parse(json, listOf("riscv64"))!!.apkUrl)
        assertEquals("https://x/all", Updates.parse(json)!!.apkUrl)
        // Even when it isn't listed first
        val allLast = """{"tag_name":"v0.7.7","assets":[
            {"name":"Vinyl-Morph-0.7.7-arm64-v8a.apk","browser_download_url":"https://x/arm64"},
            {"name":"Vinyl-Morph-0.7.7.apk","browser_download_url":"https://x/all"}]}"""
        assertEquals("https://x/all", Updates.parse(allLast, listOf("riscv64"))!!.apkUrl)
        assertEquals("https://x/arm64", Updates.parse(allLast, listOf("arm64-v8a"))!!.apkUrl)
    }

    @Test
    fun readsTheDottedChipNames() {
        val json = """{"tag_name":"v0.7.8","assets":[
            {"name":"Vinyl-Morph-0.7.8.apk","browser_download_url":"https://x/all"},
            {"name":"Vinyl-Morph-0.7.8.arm64-v8a.apk","browser_download_url":"https://x/arm64"},
            {"name":"Vinyl-Morph-0.7.8.x86_64.apk","browser_download_url":"https://x/x86_64"}]}"""
        assertEquals("https://x/arm64", Updates.parse(json, listOf("arm64-v8a"))!!.apkUrl)
        assertEquals("https://x/x86_64", Updates.parse(json, listOf("x86_64"))!!.apkUrl)
        assertEquals("https://x/all", Updates.parse(json, listOf("riscv64"))!!.apkUrl)
    }

    @Test
    fun theApkForAnyPhoneIsListedFirst() {
        // GitHub lists a release's files by name, ignoring case, and the app
        // before 0.7.7 updates to the first APK listed.
        val names = listOf("Vinyl-Morph-0.7.8.x86_64.apk", "vinyl-morph_0.7.8_all.deb",
            "Vinyl-Morph-0.7.8.armeabi-v7a.apk", "Vinyl-Morph-0.7.8.apk",
            "Vinyl-Morph-0.7.8.arm64-v8a.apk", "vinyl-morph-0.7.8-1-any.pkg.tar.zst")
        val firstApk = names.sortedBy { it.lowercase() }.first { it.endsWith(".apk") }
        assertEquals("Vinyl-Morph-0.7.8.apk", firstApk)
    }

    @Test
    fun aReleaseWithoutAnApkIsIgnored() {
        assertNull(Updates.parse("""{"tag_name":"v0.6.6","assets":[{"name":"a.deb","browser_download_url":"u"}]}"""))
        assertNull(Updates.parse("""{"assets":[]}"""))
    }
}
