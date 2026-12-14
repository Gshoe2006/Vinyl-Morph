package io.github.gshoe2006.vinylmorph

import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.enableEdgeToEdge
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import java.io.File
import kotlin.concurrent.thread

/** The toys made from this phone ([Kept]), to look at, save, share or delete,
 *  whether or not the computer is on. */
class ResultsActivity : ComponentActivity() {
    private lateinit var grid: GridLayout
    private lateinit var empty: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val pad = dp(16)
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }
        column.addView(TextView(this).apply {
            setText(R.string.kept_title)
            setTextColor(getColor(R.color.text))
            textSize = 22f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
        })
        empty = TextView(this).apply {
            setText(R.string.kept_none)
            setTextColor(getColor(R.color.muted))
            textSize = 15f
            setPadding(0, dp(12), 0, 0)
        }
        column.addView(empty)
        grid = GridLayout(this).apply { columnCount = 3 }
        column.addView(grid, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = dp(12) })
        val scroll = ScrollView(this).apply {
            setBackgroundColor(getColor(R.color.background))
            addView(column)
        }
        setContentView(scroll)
        ViewCompat.setOnApplyWindowInsetsListener(scroll) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right, bottom = bars.bottom)
            insets
        }
        show()
    }

    private fun show() {
        val files = Kept.list(this)
        empty.visibility = if (files.isEmpty()) View.VISIBLE else View.GONE
        grid.removeAllViews()
        val cell = (resources.displayMetrics.widthPixels - dp(32) - dp(8) * 2) / 3
        for (file in files) {
            val image = ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_CROP
                setBackgroundColor(getColor(R.color.card))
                contentDescription = getString(R.string.kept_toy)
                setOnClickListener { open(file) }
            }
            grid.addView(image, GridLayout.LayoutParams().apply {
                width = cell; height = cell
                setMargins(0, 0, dp(8), dp(8))
            })
            thread(name = "thumb") {
                val bitmap = decode(file, cell)
                runOnUiThread { image.setImageBitmap(bitmap) }
            }
        }
    }

    private fun open(file: File) {
        val content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        content.addView(ImageView(this).apply {
            adjustViewBounds = true
            setImageBitmap(decode(file, resources.displayMetrics.widthPixels))
            contentDescription = getString(R.string.kept_toy)
        })
        var dialog: AlertDialog? = null
        val model = Kept.model(file)
        if (model != null) {
            // Its 3D model is kept too: AR works with the computer off
            content.addView(Button(this).apply {
                setText(R.string.kept_in_room)
                setOnClickListener {
                    dialog?.dismiss()
                    if (ArActivity.supported(this@ResultsActivity)) ArActivity.open(this@ResultsActivity, model)
                    else OpenWith.model(this@ResultsActivity, model)
                }
            }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                .apply { setMargins(dp(16), dp(12), dp(16), 0) })
        }
        dialog = AlertDialog.Builder(this)
            .setView(content)
            .setPositiveButton(R.string.share) { _, _ -> share(file) }
            .setNeutralButton(R.string.delete) { _, _ -> confirmDelete(file) }
            .setNegativeButton(R.string.save) { _, _ -> save(file) }
            .show()
    }

    private fun save(file: File) {
        thread(name = "save") {
            val text = try {
                getString(R.string.saved_to, Files.save(this, file, file.name.substringAfter('-'), "image/png").folder)
            } catch (e: Exception) {
                getString(R.string.save_failed, e.message ?: e.javaClass.simpleName)
            }
            runOnUiThread { Toast.makeText(this, text, Toast.LENGTH_LONG).show() }
        }
    }

    private fun share(file: File) {
        val uri = FileProvider.getUriForFile(this, "$packageName.files", file)
        val send = Intent(Intent.ACTION_SEND)
            .setType("image/png")
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, null))
    }

    private fun confirmDelete(file: File) {
        AlertDialog.Builder(this)
            .setMessage(R.string.kept_delete)
            .setPositiveButton(R.string.delete) { _, _ ->
                Kept.delete(file)
                show()
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    /** The picture at about `size` pixels wide, without loading it all. */
    private fun decode(file: File, size: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.path, bounds)
        var sample = 1
        while (bounds.outWidth / (sample * 2) >= size) sample *= 2
        return BitmapFactory.decodeFile(file.path, BitmapFactory.Options().apply { inSampleSize = sample })
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()
}
