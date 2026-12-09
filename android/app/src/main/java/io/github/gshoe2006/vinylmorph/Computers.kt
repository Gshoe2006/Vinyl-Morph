package io.github.gshoe2006.vinylmorph

import android.content.Context
import androidx.core.content.edit
import org.json.JSONArray
import org.json.JSONObject

/** Computers this phone has connected to, the last one used, and the
 *  certificate each HTTPS computer was trusted with. */
class Computers(context: Context) {
    private val prefs = context.getSharedPreferences("computers", Context.MODE_PRIVATE)

    fun saved(): List<Computer> {
        val list = JSONArray(prefs.getString("saved", "[]"))
        return (0 until list.length()).map {
            val o = list.getJSONObject(it)
            Computer(o.getString("name"), o.getString("url"))
        }
    }

    /** Remembers `computer` as the last one used (first in the list). */
    fun remember(computer: Computer) {
        val others = saved().filter { Addresses.key(it.url) != Addresses.key(computer.url) }
        val list = JSONArray()
        (listOf(computer) + others).take(8).forEach {
            list.put(JSONObject().put("name", it.name).put("url", it.url))
        }
        prefs.edit { putString("saved", list.toString()).putString("last", computer.url) }
    }

    fun last(): Computer? {
        val url = prefs.getString("last", null) ?: return null
        return saved().firstOrNull { it.url == url }
    }

    fun forgetLast() {
        prefs.edit { remove("last") }
    }

    fun trusted(url: String): String? = prefs.getString("trust:" + Addresses.key(url), null)

    fun trust(url: String, fingerprint: String) {
        prefs.edit { putString("trust:" + Addresses.key(url), fingerprint) }
    }
}
