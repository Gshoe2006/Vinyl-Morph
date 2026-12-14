package io.github.gshoe2006.vinylmorph

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import io.github.sceneview.ar.PlacementController
import io.github.sceneview.ar.PlacementScene
import io.github.sceneview.capture.VideoSettings
import io.github.sceneview.capture.rememberSceneRecorder
import io.github.sceneview.math.Position
import io.github.sceneview.math.Scale
import io.github.sceneview.rememberEngine
import io.github.sceneview.rememberModelLoader
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread
import kotlinx.coroutines.launch

/**
 * Shows a 3D model in your room with ARCore, inside the app. Google's AR
 * viewer closes itself on some phones (seen on Android 17), so the app no
 * longer depends on it. Tap a surface to place the toy, tap again to move it;
 * pinch and twist to resize and turn it, or pick a size. The shutter saves a
 * photo of the toy in the room to the phone's Pictures (tap), or films it to
 * Movies (hold).
 */
class ArActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        val model = intent.getStringExtra(EXTRA_MODEL)?.let(::File)?.takeIf { it.isFile } ?: return finish()
        setContent {
            Viewer(
                model = model,
                onClose = { finish() },
                onOpenWith = { OpenWith.model(this, model) },
                onPhoto = ::savePhoto,
                onVideo = ::saveVideo,
            )
        }
    }

    /** Saves the photo to Pictures/Vinyl-Morph, then offers to share it. */
    private fun savePhoto(photo: Bitmap?) {
        if (photo == null) {
            Toast.makeText(this, R.string.ar_photo_failed, Toast.LENGTH_LONG).show()
            return
        }
        thread(name = "ar-photo") {
            val result = try {
                val bytes = ByteArrayOutputStream().use { out ->
                    photo.compress(Bitmap.CompressFormat.JPEG, 92, out)
                    out.toByteArray()
                }
                val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
                Files.save(this, Fetched("vinyl-morph-room-$stamp.jpg", "image/jpeg", bytes))
            } catch (e: Exception) {
                null
            } finally {
                photo.recycle()
            }
            runOnUiThread { saved(result, R.string.ar_photo_failed) }
        }
    }

    /** Saves the video (from the app's own folder) to Movies/Vinyl-Morph, then offers to share it. */
    private fun saveVideo(video: File?) {
        if (video == null) {
            Toast.makeText(this, R.string.ar_video_failed, Toast.LENGTH_LONG).show()
            return
        }
        thread(name = "ar-video") {
            val result = try {
                val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
                Files.save(this, video, "vinyl-morph-room-$stamp.mp4", "video/mp4")
            } catch (e: Exception) {
                null
            } finally {
                video.delete()
            }
            runOnUiThread { saved(result, R.string.ar_video_failed) }
        }
    }

    private fun saved(saved: Saved?, failed: Int) {
        if (isFinishing) return
        if (saved == null) {
            Toast.makeText(this, failed, Toast.LENGTH_LONG).show()
            return
        }
        AlertDialog.Builder(this)
            .setMessage(getString(R.string.saved_to, saved.folder))
            .setPositiveButton(R.string.share) { _, _ ->
                val send = Intent(Intent.ACTION_SEND)
                    .setType(saved.mime)
                    .putExtra(Intent.EXTRA_STREAM, saved.uri)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                startActivity(Intent.createChooser(send, null))
            }
            .setNegativeButton(android.R.string.ok, null)
            .show()
    }

    companion object {
        private const val EXTRA_MODEL = "model"

        /** Whether this phone can run ARCore (it may still need installing,
         *  which the viewer offers). False when unsure, so the caller falls back. */
        fun supported(context: Context): Boolean = try {
            val availability = ArCoreApk.getInstance().checkAvailability(context)
            availability.isSupported ||
                availability == ArCoreApk.Availability.UNKNOWN_CHECKING
        } catch (e: Exception) {
            false
        }

        fun open(context: Context, model: File) {
            context.startActivity(Intent(context, ArActivity::class.java).putExtra(EXTRA_MODEL, model.path))
        }
    }
}

@Composable
private fun Viewer(
    model: File,
    onClose: () -> Unit,
    onOpenWith: () -> Unit,
    onPhoto: (Bitmap?) -> Unit,
    onVideo: (File?) -> Unit,
) {
    val engine = rememberEngine()
    val recorder = rememberSceneRecorder()
    val scope = rememberCoroutineScope()
    val modelLoader = rememberModelLoader(engine)
    var controller by remember { mutableStateOf<PlacementController?>(null) }
    var placed by remember { mutableStateOf(false) }
    var size by remember { mutableIntStateOf(DEFAULT_SIZE) }
    val videoDone by rememberUpdatedState(onVideo)
    LaunchedEffect(recorder) {
        recorder.onRecordingFinished = { recording -> videoDone(recording?.file) }
    }

    Box(Modifier.fillMaxSize()) {
        PlacementScene(
            modifier = Modifier.fillMaxSize(),
            engine = engine,
            modelLoader = modelLoader,
            coaching = true,
            surfaceMirrorer = recorder.surfaceMirrorer,
            onPlaced = { anchor: Anchor ->
                placed = true
                // Each tap makes a new anchor; only the newest shows the toy,
                // so tapping again moves it.
                if (controller?.anchors?.lastOrNull() == anchor) {
                    val instance = remember(anchor) { modelLoader.createModelInstance(model) }
                    AnchorNode(anchor = anchor) {
                        ModelNode(
                            modelInstance = instance,
                            centerOrigin = Position(0f, -1f, 0f),  // stand on the surface
                            scale = Scale(SIZES_M[size] / MODEL_HEIGHT_M),
                            isEditable = true,
                        )
                    }
                }
            },
            content = { controller = it },
        )

        Column(
            Modifier
                .fillMaxWidth()
                .safeDrawingPadding()
                .padding(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Chip(stringResource(R.string.ar_close), onClose)
                Spacer(Modifier.weight(1f))
                Chip(stringResource(R.string.ar_open_with), onOpenWith)
            }
            if (placed && !recorder.isRecording) {
                Row(Modifier.padding(top = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    // Back to the start: the toy goes, at its first size, to be placed again
                    Chip(stringResource(R.string.ar_reset)) {
                        controller?.clear()
                        placed = false
                        size = DEFAULT_SIZE
                    }
                    Spacer(Modifier.width(10.dp))
                    Chip(stringResource(R.string.ar_size, stringResource(SIZE_LABELS[size]))) {
                        size = (size + 1) % SIZES_M.size
                    }
                }
            }
        }

        if (placed) {
            val shutter = stringResource(R.string.ar_shutter)
            Column(
                Modifier
                    .align(Alignment.BottomCenter)
                    .safeDrawingPadding()
                    .padding(bottom = 24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                val seconds = recorder.elapsedMillis / 1000
                BasicText(
                    if (recorder.isRecording) "● %d:%02d".format(seconds / 60, seconds % 60)
                    else stringResource(R.string.ar_hint_placed),
                    style = TextStyle(color = if (recorder.isRecording) RECORDING else Color.White, fontSize = 14.sp),
                    modifier = Modifier
                        .background(Color(0x99000000), RoundedCornerShape(16.dp))
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                )
                // The shutter, like a camera app's: tap for a photo, hold to film
                Box(
                    Modifier
                        .padding(top = 16.dp)
                        .size(72.dp)
                        .border(4.dp, Color.White, CircleShape)
                        .padding(if (recorder.isRecording) 20.dp else 8.dp)
                        .background(
                            if (recorder.isRecording) RECORDING else Color(0xCCFFFFFF),
                            if (recorder.isRecording) RoundedCornerShape(6.dp) else CircleShape,
                        )
                        .semantics { contentDescription = shutter }
                        .pointerInput(recorder) {
                            detectTapGestures(
                                onTap = { scope.launch { onPhoto(recorder.takePhoto()) } },
                                onLongPress = {
                                    if (!recorder.startRecording(
                                            settings = VideoSettings(maxDurationMillis = MAX_VIDEO_MS))) {
                                        onVideo(null)
                                    }
                                },
                                onPress = {
                                    tryAwaitRelease()
                                    if (recorder.isRecording) recorder.stopRecording()
                                },
                            )
                        },
                )
            }
        }
    }
}

/** The 3D model's own height (model3d.GLB_HEIGHT_M), and the sizes offered. */
private const val MODEL_HEIGHT_M = 0.3f
private val SIZES_M = listOf(0.1f, 0.3f, 1.0f)
private val SIZE_LABELS = listOf(R.string.ar_size_small, R.string.ar_size_toy, R.string.ar_size_big)
private const val DEFAULT_SIZE = 1
private const val MAX_VIDEO_MS = 60_000L
private val RECORDING = Color(0xFFE5484D)

@Composable
private fun Chip(label: String, onClick: () -> Unit) {
    BasicText(
        label,
        style = TextStyle(color = Color.White, fontSize = 15.sp),
        modifier = Modifier
            .background(Color(0x99000000), RoundedCornerShape(20.dp))
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 10.dp),
    )
}
