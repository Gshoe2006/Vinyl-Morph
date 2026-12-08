"""The 3D Model window: turn the toy's 3D relief model around and save it as a
photo, a turntable video or a model file."""
import io
import os
import threading
from typing import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk  # noqa: E402

import model3d  # noqa: E402

PREVIEW_SIZE = 420
PHOTO_SIZE = 1024
VIDEO_SIZE = 640
DEFAULT_ANGLE = 30.0
DEFAULT_TILT = 10.0
MOTION_CHOICES = [(model3d.MOTION_SPIN, "Full turn"), (model3d.MOTION_SWAY, "Sway")]
# Model formats: (extension, label, what it's for), in the Save Model drop-down.
MODEL_CHOICES = [(".glb", "GLB", "for 3D viewers, Blender and the web"),
                 (".stl", "STL", "for 3D printing"),
                 (".usdz", "USDZ", "for AR on iPhone and iPad")]
PHOTO_FILTERS = [("PNG image", ["*.png"])]
VIDEO_FILTERS = [("Videos and animations", ["*.mp4", "*.webm", "*.webp", "*.gif"])]


def file_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3))} KB"


def model_label(index: int, size: int = 0) -> str:
    _ext, name, _use = MODEL_CHOICES[index]
    return f"{name} ({file_size(size)})" if size else name


def _texture(image) -> Gdk.Texture:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    loader = GdkPixbuf.PixbufLoader.new_with_type("png")
    loader.write(buf.getvalue())
    loader.close()
    return Gdk.Texture.new_for_pixbuf(loader.get_pixbuf())


def video_name() -> str:
    """MP4 when ffmpeg can make it, else animated WebP, which needs nothing."""
    return "pooltoy_turntable.mp4" if model3d.ffmpeg_path() else "pooltoy_turntable.webp"


def model_path(path: str, ext: str = ".glb") -> str:
    """Adds the chosen format's extension to a model file name without one."""
    return path if os.path.splitext(path)[1] else path + ext


class ModelViewer:
    """Shows `mesh` and saves from it. `parent` is the main window, used for
    file dialogs; `say` reports to the main window's status line."""

    def __init__(self, parent: Gtk.Window, mesh: model3d.ReliefMesh, say: Callable[[str], None]):
        self.parent = parent
        self.say = say
        self.renderer = model3d.TurntableRenderer(mesh)
        self.mesh = mesh
        self._render_lock = threading.Lock()   # the renderer isn't thread-safe
        self._preview_busy = False
        self._preview_again = False
        self._saving = False
        self._closed = threading.Event()

        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        content.set_margin_top(12)
        content.set_margin_bottom(18)
        content.set_margin_start(18)
        content.set_margin_end(18)

        self.picture = Gtk.Picture()
        self.picture.set_size_request(PREVIEW_SIZE, PREVIEW_SIZE)
        self.picture.set_can_shrink(True)
        self.picture.set_content_fit(Gtk.ContentFit.CONTAIN)
        self.picture.set_halign(Gtk.Align.CENTER)  # the card hugs the square picture
        self.picture.add_css_class("card")
        content.append(self.picture)

        self.angle_scale = self._slider(content, "Turn", -180, 180, DEFAULT_ANGLE,
                                        "Turn the toy around (degrees)")
        self.tilt_scale = self._slider(content, "Tilt", -20, 45, DEFAULT_TILT,
                                       "Look from above or below (degrees)")

        note = Gtk.Label(label="Only the front comes from the picture: the back is a "
                               "rounded guess.", wrap=True, xalign=0)
        note.add_css_class("dim-label")
        note.add_css_class("caption")
        content.append(note)

        self.progress = Gtk.ProgressBar(visible=False)
        content.append(self.progress)

        buttons = Gtk.Box(spacing=8, homogeneous=False)
        self.photo_btn = Gtk.Button(label="Save Photo…")
        self.photo_btn.set_tooltip_text("Save this view as a PNG with a transparent background")
        self.photo_btn.connect("clicked", lambda _b: self._ask(
            "Save 3D Photo", "pooltoy_3d.png", self._save_photo, PHOTO_FILTERS))
        buttons.append(self.photo_btn)

        video = Gtk.Box()
        video.add_css_class("linked")
        self.motion_dropdown = Gtk.DropDown.new_from_strings([label for _k, label in MOTION_CHOICES])
        self.motion_dropdown.set_tooltip_text(
            "Full turn shows every side; Sway rocks side to side, keeping the guessed back hidden")
        self.video_btn = Gtk.Button(label="Save Video…")
        self.video_btn.set_tooltip_text(
            "Save a looping turntable video: MP4, WebM (both need ffmpeg), WebP or GIF, "
            "chosen by the file name's ending")
        self.video_btn.connect("clicked", lambda _b: self._ask(
            "Save Turntable Video", video_name(), self._save_video, VIDEO_FILTERS))
        video.append(self.motion_dropdown)
        video.append(self.video_btn)
        buttons.append(video)

        spacer = Gtk.Box(hexpand=True)
        buttons.append(spacer)
        model = Gtk.Box()
        model.add_css_class("linked")
        self.model_labels = Gtk.StringList.new([model_label(i) for i in range(len(MODEL_CHOICES))])
        self.model_dropdown = Gtk.DropDown(model=self.model_labels)
        self.model_dropdown.set_tooltip_text("  ·  ".join(
            f"{name}: {use}" for _ext, name, use in MODEL_CHOICES))
        self.model_btn = Gtk.Button(label="Save Model…")
        self.model_btn.add_css_class("suggested-action")
        self.model_btn.set_tooltip_text("Save the 3D model in the chosen format")
        self.model_btn.connect("clicked", lambda _b: self._ask_model())
        model.append(self.model_dropdown)
        model.append(self.model_btn)
        buttons.append(model)
        self._model_bytes = {}  # each format's file, made in the background for its size
        self._measure_models()
        content.append(buttons)

        header = Adw.HeaderBar()
        if hasattr(Adw, "Dialog"):  # libadwaita 1.5+
            view = Adw.ToolbarView()
            view.add_top_bar(header)
            view.set_content(content)
            self.window = Adw.Dialog(title="3D Model", content_width=PREVIEW_SIZE + 60)
            self.window.set_child(view)
            self.window.connect("closed", self._on_closed)
        else:
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            box.append(header)
            box.append(content)
            self.window = Adw.Window(transient_for=parent, modal=True, title="3D Model")
            self.window.set_content(box)
            self.window.connect("close-request", self._on_closed)

        for scale in (self.angle_scale, self.tilt_scale):
            scale.connect("value-changed", lambda _s: self._update_preview())
        self._update_preview()

    def present(self):
        if isinstance(self.window, Gtk.Window):
            self.window.present()
        else:
            self.window.present(self.parent)

    def _slider(self, box: Gtk.Box, title: str, low: float, high: float, value: float,
                tooltip: str) -> Gtk.Scale:
        row = Gtk.Box(spacing=12)
        label = Gtk.Label(label=title, xalign=0)
        label.set_size_request(40, -1)
        scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, low, high, 1)
        scale.set_value(value)
        scale.set_hexpand(True)
        scale.set_tooltip_text(tooltip)
        scale.add_mark(0, Gtk.PositionType.BOTTOM, None)
        # The value in a fixed-width label, so both sliders end at the same place.
        value_label = Gtk.Label(xalign=1, width_chars=5)
        value_label.add_css_class("numeric")
        value_label.set_label(f"{value:.0f}°")
        scale.connect("value-changed", lambda s: value_label.set_label(f"{s.get_value():.0f}°"))
        row.append(label)
        row.append(scale)
        row.append(value_label)
        box.append(row)
        return scale

    def _view(self):
        return self.angle_scale.get_value(), self.tilt_scale.get_value()

    def _on_closed(self, *_args):
        self._closed.set()  # stops a video being written; its partial file is removed
        return False

    # ------------------------------------------------------------ preview

    def _update_preview(self):
        """Renders the current view off the main thread; slider moves made
        meanwhile are folded into one more render."""
        if self._preview_busy:
            self._preview_again = True
            return
        self._preview_busy = True
        angle, tilt = self._view()

        def work():
            with self._render_lock:
                frame = self.renderer.render(angle, size=PREVIEW_SIZE, tilt=tilt, supersample=1)
            GLib.idle_add(self._show_preview, model3d.on_background(frame))

        threading.Thread(target=work, daemon=True).start()

    def _show_preview(self, image):
        self.picture.set_paintable(_texture(image))
        self._preview_busy = False
        if self._preview_again:
            self._preview_again = False
            self._update_preview()
        return False

    # ------------------------------------------------------------ saving

    def _measure_models(self):
        """Makes each model file in the background, to show its size in the
        drop-down; saving then writes the file already made."""
        mesh = self.mesh

        def work():
            for i, (ext, _name, _use) in enumerate(MODEL_CHOICES):
                if self._closed.is_set():
                    return
                try:
                    data = model3d.MODEL_FORMATS[ext](mesh)
                except Exception as exc:  # shown when saving, which tries again
                    print(f"couldn't make the {ext} model ({exc})")
                    continue
                GLib.idle_add(self._measured, i, ext, data)

        threading.Thread(target=work, daemon=True).start()

    def _measured(self, index: int, ext: str, data: bytes):
        self._model_bytes[ext] = data
        selected = self.model_dropdown.get_selected()
        self.model_labels.splice(index, 1, [model_label(index, len(data))])
        self.model_dropdown.set_selected(selected)
        return False

    def _ask_model(self):
        ext, name, use = MODEL_CHOICES[self.model_dropdown.get_selected()]
        self._ask("Save 3D Model", "pooltoy_3d" + ext, self._save_model,
                  [(f"{name} model ({use})", ["*" + ext])])

    def _ask(self, title: str, name: str, on_path: Callable[[str], None], filters=()):
        if self._saving:
            return
        dialog = Gtk.FileDialog(title=title, initial_name=name)
        if filters:
            store = Gio.ListStore.new(Gtk.FileFilter)
            for label, patterns in filters:
                f = Gtk.FileFilter(name=label)
                for pattern in patterns:
                    f.add_pattern(pattern)
                store.append(f)
            everything = Gtk.FileFilter(name="All files")
            everything.add_pattern("*")
            store.append(everything)
            dialog.set_filters(store)
            dialog.set_default_filter(store.get_item(0))

        def done(d, result):
            try:
                gfile = d.save_finish(result)
            except GLib.Error:
                return
            if gfile and gfile.get_path():
                on_path(gfile.get_path())

        dialog.save(self.parent, None, done)

    def _set_saving(self, saving: bool):
        self._saving = saving
        for widget in (self.photo_btn, self.video_btn, self.model_btn, self.model_dropdown,
                       self.motion_dropdown):
            widget.set_sensitive(not saving)
        self.progress.set_visible(saving)
        self.progress.set_fraction(0.0)

    def _run(self, job: Callable[[], str], start_message: str):
        """Runs a save in the background and reports how it went."""
        self._set_saving(True)
        self.say(start_message)

        def work():
            try:
                message = job()
            except Exception as exc:
                message = f"Couldn't save: {exc}"
            GLib.idle_add(self._finish, message)

        threading.Thread(target=work, daemon=True).start()

    def _finish(self, message: str):
        self._set_saving(False)
        self.say(message)
        return False

    def _save_photo(self, path: str):
        angle, tilt = self._view()

        def job():
            with self._render_lock:
                image = self.renderer.render(angle, size=PHOTO_SIZE, tilt=tilt)
            image.save(path, format="PNG")
            return f"Saved 3D photo to {path}"

        self._run(job, "Saving 3D photo...")

    def _save_model(self, path: str):
        path = model_path(path, MODEL_CHOICES[self.model_dropdown.get_selected()][0])
        ready = self._model_bytes.get(os.path.splitext(path)[1].lower())

        def job():
            if ready is not None:
                with open(path, "wb") as f:
                    f.write(ready)
            else:
                model3d.save_model(self.mesh, path)
            return f"Saved 3D model to {path}"

        self._run(job, "Saving 3D model...")

    def _save_video(self, path: str):
        motion = MOTION_CHOICES[self.motion_dropdown.get_selected()][0]
        _angle, tilt = self._view()

        def progress(k, n):
            GLib.idle_add(self.progress.set_fraction, k / float(n))

        def job():
            with self._render_lock:
                frames = model3d.write_turntable(
                    self.renderer, path, motion=motion, size=VIDEO_SIZE, tilt=tilt,
                    progress=progress, cancelled=self._closed.is_set)
            if not frames:
                return "Turntable video cancelled."
            return f"Saved turntable video to {path}"

        self._run(job, "Saving turntable video...")
