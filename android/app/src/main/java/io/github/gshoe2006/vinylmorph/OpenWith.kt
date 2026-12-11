package io.github.gshoe2006.vinylmorph

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File

/** Opening a 3D model in another app on the phone (a 3D viewer, an AR app). */
object OpenWith {
    const val GLB = "model/gltf-binary"

    /** A model the app holds privately, such as the one in the AR viewer. */
    fun model(context: Context, file: File) {
        val uri = FileProvider.getUriForFile(context, context.packageName + ".files", file)
        view(context, uri, GLB)
    }

    /** Asks which app should open `uri`, or says no app can. */
    fun view(context: Context, uri: Uri, mime: String) {
        val intent = Intent(Intent.ACTION_VIEW)
            .setDataAndType(uri, mime)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        val apps = context.packageManager.queryIntentActivities(intent, PackageManager.MATCH_DEFAULT_ONLY)
            .filter { it.activityInfo.packageName != context.packageName }
        if (apps.isEmpty()) {
            Toast.makeText(context, R.string.no_model_app, Toast.LENGTH_LONG).show()
            return
        }
        context.startActivity(Intent.createChooser(intent, context.getString(R.string.open_model_with)))
    }

    /** Where the model for the AR viewer is kept: one at a time. */
    fun cacheFile(context: Context): File {
        val dir = File(context.cacheDir, "models").apply { mkdirs() }
        dir.listFiles()?.forEach { it.delete() }
        return File(dir, "vinyl-morph-${System.currentTimeMillis()}.glb")
    }
}
