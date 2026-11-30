import io
import os
import random
import threading
from typing import Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk, Pango
from PIL import Image

from backend import (
    FAMILY_SD15,
    InflatoEngine,
    MorphCancelled,
    MorphParams,
    check_sd15_checkpoint,
    inspect_lora,
)


BG_MODE_KEYS = ["original", "studio", "transparent"]
BG_MODE_LABELS = ["Original Background", "Studio Backdrop", "Transparent PNG"]

VINYL_STYLE_KEYS = ["natural", "tinted", "translucent"]
VINYL_STYLE_LABELS = [
    "Natural Colors (Opaque)",
    "Tinted Opaque PVC",
    "Translucent Clear PVC",
]

QUALITY_KEYS = ["fast", "balanced", "best"]
QUALITY_LABELS = ["Fast (15 steps)", "Balanced (30 steps)", "Best (45 steps)"]
QUALITY_STEPS = {"fast": 15, "balanced": 30, "best": 45}

SEED_MAX = 2**32 - 1


def pil_to_pixbuf(pil_img: Image.Image) -> GdkPixbuf.Pixbuf:
    buf = io.BytesIO()
    pil_img.convert("RGBA").save(buf, format="PNG")
    loader = GdkPixbuf.PixbufLoader.new_with_type("png")
    loader.write(buf.getvalue())
    loader.close()
    return loader.get_pixbuf()


class InteractiveImageCanvas(Gtk.DrawingArea):
    """Displays the input image and lets the user click to place the PVC air valve."""

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self.manual_mode: bool = False
        self.valve_xy = (0.72, 0.75)  # Normalized
        self._img_rect = (0.0, 0.0, 1.0, 1.0)

        self.set_draw_func(self._on_draw)

        click = Gtk.GestureClick.new()
        click.connect("pressed", self._on_click)
        self.add_controller(click)

    def set_pil_image(self, img: Image.Image):
        self.pixbuf = pil_to_pixbuf(img)
        self.queue_draw()

    def set_manual_mode(self, enabled: bool):
        self.manual_mode = enabled
        self.set_cursor_from_name("crosshair" if enabled else "default")
        self.queue_draw()

    def _on_draw(self, _area, cr: cairo.Context, width: int, height: int):
        cr.set_source_rgb(0.13, 0.13, 0.15)
        cr.paint()

        if not self.pixbuf:
            cr.set_source_rgb(0.55, 0.55, 0.60)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(15)
            text = "Click 'Open Photo' to load a human or animal portrait"
            ext = cr.text_extents(text)
            cr.move_to((width - ext.width) / 2, (height + ext.height) / 2)
            cr.show_text(text)
            return

        pw, ph = self.pixbuf.get_width(), self.pixbuf.get_height()
        scale = min(width / pw, height / ph) * 0.96
        dw, dh = pw * scale, ph * scale
        dx, dy = (width - dw) / 2, (height - dh) / 2
        self._img_rect = (dx, dy, dw, dh)

        cr.save()
        cr.translate(dx, dy)
        cr.scale(scale, scale)
        Gdk.cairo_set_source_pixbuf(cr, self.pixbuf, 0, 0)
        cr.paint()
        cr.restore()

        if self.manual_mode:
            vx = dx + self.valve_xy[0] * dw
            vy = dy + self.valve_xy[1] * dh

            cr.set_source_rgba(0.20, 0.75, 1.0, 0.35)
            cr.arc(vx, vy, 18, 0, 6.28318)
            cr.fill_preserve()

            cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
            cr.set_line_width(2.2)
            cr.stroke()

            cr.arc(vx, vy, 5, 0, 6.28318)
            cr.fill()

    def _on_click(self, _gesture, _n_press, x: float, y: float):
        if not self.manual_mode or not self.pixbuf:
            return
        dx, dy, dw, dh = self._img_rect
        if dx <= x <= dx + dw and dy <= y <= dy + dh:
            nx = (x - dx) / dw
            ny = (y - dy) / dh
            self.valve_xy = (max(0.05, min(0.95, nx)), max(0.05, min(0.95, ny)))
            self.queue_draw()


class OutputPreviewCanvas(Gtk.DrawingArea):
    """Renders the morphed result, drawing an alpha checkerboard when transparent."""

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self.show_checkerboard: bool = False
        self.set_draw_func(self._on_draw)

    def clear(self):
        self.pixbuf = None
        self.queue_draw()

    def set_result(self, img: Image.Image, is_transparent: bool):
        self.pixbuf = pil_to_pixbuf(img)
        self.show_checkerboard = is_transparent
        self.queue_draw()

    @staticmethod
    def _draw_checkerboard(cr: cairo.Context, x: float, y: float, w: float, h: float):
        tile = 16
        cr.save()
        cr.rectangle(x, y, w, h)
        cr.clip()

        cr.set_source_rgb(0.22, 0.22, 0.25)
        cr.paint()

        cr.set_source_rgb(0.30, 0.30, 0.34)
        cols = int(w // tile) + 2
        rows = int(h // tile) + 2
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 0:
                    cr.rectangle(x + c * tile, y + r * tile, tile, tile)
        cr.fill()
        cr.restore()

    def _on_draw(self, _area, cr: cairo.Context, width: int, height: int):
        cr.set_source_rgb(0.13, 0.13, 0.15)
        cr.paint()

        if not self.pixbuf:
            cr.set_source_rgb(0.45, 0.45, 0.50)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(15)
            text = "Morphed pooltoy output will appear here"
            ext = cr.text_extents(text)
            cr.move_to((width - ext.width) / 2, (height + ext.height) / 2)
            cr.show_text(text)
            return

        pw, ph = self.pixbuf.get_width(), self.pixbuf.get_height()
        scale = min(width / pw, height / ph) * 0.96
        dw, dh = pw * scale, ph * scale
        dx, dy = (width - dw) / 2, (height - dh) / 2

        if self.show_checkerboard:
            self._draw_checkerboard(cr, dx, dy, dw, dh)

        cr.save()
        cr.translate(dx, dy)
        cr.scale(scale, scale)
        Gdk.cairo_set_source_pixbuf(cr, self.pixbuf, 0, 0)
        cr.paint()
        cr.restore()


class InflatoMorphWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application):
        super().__init__(application=app, title="Vinyl-Morph (InflatoMorph)")
        self.set_default_size(1260, 780)

        self.engine = InflatoEngine()
        self.source_image: Optional[Image.Image] = None
        self.result_image: Optional[Image.Image] = None
        self.lora_path: Optional[str] = None
        self.sd15_base_path: Optional[str] = None  # None = default Stable Diffusion 1.5
        self.is_busy = False
        self.cancel_event: Optional[threading.Event] = None

        self._build_ui()

    def _build_ui(self):
        toolbar_view = Adw.ToolbarView()
        self.set_content(toolbar_view)

        header = Adw.HeaderBar()
        toolbar_view.add_top_bar(header)

        open_btn = Gtk.Button(label="Open Photo")
        open_btn.add_css_class("suggested-action")
        open_btn.connect("clicked", self._on_open_clicked)
        header.pack_start(open_btn)

        self.lora_btn = Gtk.Button(label="Load Pooltoy LoRA (Optional)")
        self.lora_btn.connect("clicked", self._on_lora_clicked)
        header.pack_start(self.lora_btn)

        self.sd15_base_btn = Gtk.Button(label="SD 1.5 Base: Default")
        self.sd15_base_btn.set_tooltip_text("Choose an SD 1.5 checkpoint to use with SD 1.5 LoRAs")
        self.sd15_base_btn.connect("clicked", self._on_sd15_base_clicked)
        self.sd15_base_btn.set_visible(False)  # shown while an SD 1.5 LoRA is loaded
        header.pack_start(self.sd15_base_btn)

        self.save_btn = Gtk.Button(label="Export PNG")
        self.save_btn.set_sensitive(False)
        self.save_btn.connect("clicked", self._on_save_clicked)
        header.pack_end(self.save_btn)

        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        root_box.set_margin_top(12)
        root_box.set_margin_bottom(14)
        root_box.set_margin_start(16)
        root_box.set_margin_end(16)
        toolbar_view.set_content(root_box)

        panels_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        panels_box.set_vexpand(True)
        root_box.append(panels_box)

        left_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left_col.set_hexpand(True)
        lbl_orig = Gtk.Label(label="Original Photo")
        lbl_orig.add_css_class("title-4")
        left_col.append(lbl_orig)

        left_frame = Gtk.Frame()
        self.input_canvas = InteractiveImageCanvas()
        left_frame.set_child(self.input_canvas)

        drop_target = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop_target.connect("drop", self._on_photo_dropped)
        self.input_canvas.add_controller(drop_target)
        left_col.append(left_frame)
        panels_box.append(left_col)

        arrow_lbl = Gtk.Label(label="»")
        arrow_lbl.add_css_class("title-1")
        arrow_lbl.set_valign(Gtk.Align.CENTER)
        panels_box.append(arrow_lbl)

        right_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        right_col.set_hexpand(True)
        lbl_morph = Gtk.Label(label="Morphed Toy")
        lbl_morph.add_css_class("title-4")
        right_col.append(lbl_morph)

        right_frame = Gtk.Frame()
        self.output_canvas = OutputPreviewCanvas()
        right_frame.set_child(self.output_canvas)
        right_col.append(right_frame)
        panels_box.append(right_col)

        status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.status_label = Gtk.Label(
            label=f"Backend ready ({self.engine.device.upper()} mode). Load a photo to begin."
        )
        self.status_label.set_xalign(0.0)
        self.status_label.set_hexpand(True)
        # Long messages (errors, saved paths) wrap instead of widening the window.
        self.status_label.set_wrap(True)
        self.status_label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        status_row.append(self.status_label)

        self.progress = Gtk.ProgressBar()
        self.progress.set_size_request(240, -1)
        self.progress.set_valign(Gtk.Align.CENTER)
        status_row.append(self.progress)
        root_box.append(status_row)

        ctrl_frame = Gtk.Frame()
        outer_ctrl = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=18)
        outer_ctrl.set_margin_top(10)
        outer_ctrl.set_margin_bottom(10)
        outer_ctrl.set_margin_start(14)
        outer_ctrl.set_margin_end(14)
        ctrl_frame.set_child(outer_ctrl)
        root_box.append(ctrl_frame)

        rows_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        rows_box.set_hexpand(True)
        outer_ctrl.append(rows_box)

        sliders_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=18)
        self.gloss_scale = self._make_slider(sliders_row, "Material Gloss", 0.85)
        self.inflation_scale = self._make_slider(sliders_row, "Inflation Level", 0.75)
        self.seam_scale = self._make_slider(sliders_row, "Seam Prominence", 0.70)
        self.lora_scale = self._make_slider(sliders_row, "LoRA Strength", 0.85)
        self.lora_scale.get_parent().set_visible(False)  # shown once a LoRA is loaded
        rows_box.append(sliders_row)

        opts_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=20)
        rows_box.append(opts_row)

        vinyl_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        vinyl_box.set_valign(Gtk.Align.CENTER)
        vinyl_lbl = Gtk.Label(label="Vinyl Finish:")
        self.vinyl_dropdown = Gtk.DropDown.new_from_strings(VINYL_STYLE_LABELS)
        self.vinyl_dropdown.set_selected(0)
        self.vinyl_dropdown.connect("notify::selected", self._on_vinyl_style_changed)

        color_dialog = Gtk.ColorDialog(with_alpha=False)
        default_rgba = Gdk.RGBA()
        default_rgba.parse("rgb(0,175,255)")
        self.tint_btn = Gtk.ColorDialogButton(dialog=color_dialog)
        self.tint_btn.set_rgba(default_rgba)
        self.tint_btn.set_tooltip_text("Choose PVC Tint Color")
        self.tint_btn.set_sensitive(False)

        vinyl_box.append(vinyl_lbl)
        vinyl_box.append(self.vinyl_dropdown)
        vinyl_box.append(self.tint_btn)
        opts_row.append(vinyl_box)

        bg_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bg_box.set_valign(Gtk.Align.CENTER)
        bg_lbl = Gtk.Label(label="Background:")
        self.bg_dropdown = Gtk.DropDown.new_from_strings(BG_MODE_LABELS)
        self.bg_dropdown.set_selected(0)
        self.bg_dropdown.connect("notify::selected", self._on_bg_mode_changed)
        bg_box.append(bg_lbl)
        bg_box.append(self.bg_dropdown)
        opts_row.append(bg_box)

        valve_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        valve_box.set_valign(Gtk.Align.CENTER)
        valve_lbl = Gtk.Label(label="Manual Valve:")
        self.valve_switch = Gtk.Switch()
        self.valve_switch.set_valign(Gtk.Align.CENTER)
        self.valve_switch.connect("notify::active", self._on_valve_mode_toggled)
        self.valve_hint = Gtk.Label(label="Auto")
        valve_box.append(valve_lbl)
        valve_box.append(self.valve_switch)
        valve_box.append(self.valve_hint)
        opts_row.append(valve_box)

        gen_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=20)
        rows_box.append(gen_row)

        quality_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        quality_box.set_valign(Gtk.Align.CENTER)
        quality_lbl = Gtk.Label(label="Quality:")
        self.quality_dropdown = Gtk.DropDown.new_from_strings(QUALITY_LABELS)
        self.quality_dropdown.set_selected(QUALITY_KEYS.index("balanced"))
        self.quality_dropdown.set_tooltip_text("Fewer steps finish sooner; more steps add detail")
        quality_box.append(quality_lbl)
        quality_box.append(self.quality_dropdown)
        gen_row.append(quality_box)

        seed_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        seed_box.set_valign(Gtk.Align.CENTER)
        seed_lbl = Gtk.Label(label="Seed:")
        self.seed_spin = Gtk.SpinButton.new_with_range(0, SEED_MAX, 1)
        self.seed_spin.set_digits(0)
        self.seed_spin.set_width_chars(11)
        self.seed_spin.set_value(random.randint(0, SEED_MAX))
        self.seed_spin.set_sensitive(False)
        self.seed_spin.set_tooltip_text("The same seed and settings give the same result")
        self.seed_random_check = Gtk.CheckButton(label="Random")
        self.seed_random_check.set_active(True)
        self.seed_random_check.set_tooltip_text("Pick a new seed for every morph")
        self.seed_random_check.connect("toggled", self._on_seed_random_toggled)
        seed_box.append(seed_lbl)
        seed_box.append(self.seed_spin)
        seed_box.append(self.seed_random_check)
        gen_row.append(seed_box)

        self.morph_btn = Gtk.Button(label="Morph!")
        self.morph_btn.add_css_class("suggested-action")
        self.morph_btn.add_css_class("pill")
        self.morph_btn.set_size_request(148, 68)
        self.morph_btn.set_valign(Gtk.Align.CENTER)
        self.morph_btn.set_sensitive(False)
        self.morph_btn.connect("clicked", self._on_morph_clicked)
        outer_ctrl.append(self.morph_btn)

    @staticmethod
    def _make_slider(parent: Gtk.Box, title: str, default: float) -> Gtk.Scale:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        box.set_hexpand(True)
        lbl = Gtk.Label(label=title)
        lbl.set_xalign(0.0)
        scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 1.0, 0.05)
        scale.set_value(default)
        scale.set_draw_value(True)
        scale.set_value_pos(Gtk.PositionType.RIGHT)
        box.append(lbl)
        box.append(scale)
        parent.append(box)
        return scale

    def _get_selected_tint_rgb(self) -> Tuple[int, int, int]:
        rgba = self.tint_btn.get_rgba()
        return (
            int(round(rgba.red * 255)),
            int(round(rgba.green * 255)),
            int(round(rgba.blue * 255)),
        )

    def _on_vinyl_style_changed(self, dropdown: Gtk.DropDown, _pspec):
        style_key = VINYL_STYLE_KEYS[dropdown.get_selected()]
        self.tint_btn.set_sensitive(style_key in ("tinted", "translucent"))

    def _on_bg_mode_changed(self, dropdown: Gtk.DropDown, _pspec):
        if self.is_busy or not self.engine.has_cache():
            return
        bg_mode = BG_MODE_KEYS[dropdown.get_selected()]
        recomposited = self.engine.recomposite_cached(bg_mode)
        if recomposited is not None:
            self.result_image = recomposited
            self.output_canvas.set_result(
                recomposited, is_transparent=(bg_mode == "transparent")
            )
            self.status_label.set_label(
                f"Switched background to '{BG_MODE_LABELS[dropdown.get_selected()]}' (cached)."
            )

    def _on_valve_mode_toggled(self, switch: Gtk.Switch, _pspec):
        active = switch.get_active()
        self.input_canvas.set_manual_mode(active)
        self.valve_hint.set_label("Click Photo" if active else "Auto")

    def _on_seed_random_toggled(self, check: Gtk.CheckButton):
        self.seed_spin.set_sensitive(not check.get_active())

    def _on_open_clicked(self, _btn):
        dialog = Gtk.FileDialog(title="Select Human or Animal Photo")
        img_filter = Gtk.FileFilter()
        img_filter.set_name("Images (PNG, JPG, WEBP)")
        img_filter.add_mime_type("image/png")
        img_filter.add_mime_type("image/jpeg")
        img_filter.add_mime_type("image/webp")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(img_filter)
        dialog.set_filters(filters)
        dialog.open(self, None, self._on_file_opened)

    def _on_file_opened(self, dialog: Gtk.FileDialog, result):
        try:
            gfile = dialog.open_finish(result)
            if gfile:
                self._load_source_photo(gfile.get_path())
        except GLib.Error:
            pass

    def _on_photo_dropped(self, _target: Gtk.DropTarget, value, _x: float, _y: float) -> bool:
        files = value.get_files()
        if not files or not files[0].get_path():
            self.status_label.set_label("Drop a photo file from your computer.")
            return False
        return self._load_source_photo(files[0].get_path())

    def _load_source_photo(self, path: str) -> bool:
        if self.is_busy:
            self.status_label.set_label("Wait for the current morph to finish, or cancel it.")
            return False
        try:
            image = Image.open(path).convert("RGB")
        except (OSError, ValueError):
            self.status_label.set_label(f"Not an image Vinyl-Morph can open: {os.path.basename(path)}")
            return False
        self.source_image = image
        self.engine.clear_cache()
        self.result_image = None
        self.output_canvas.clear()
        self.save_btn.set_sensitive(False)
        self.input_canvas.set_pil_image(self.source_image)
        self.morph_btn.set_sensitive(True)
        self.status_label.set_label(f"Loaded: {os.path.basename(path)}")
        return True

    def _on_lora_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label("Wait for the current morph to finish, or cancel it.")
            return
        dialog = Gtk.FileDialog(title="Select Pooltoy LoRA for SDXL or SD 1.5 (.safetensors)")
        lora_filter = Gtk.FileFilter()
        lora_filter.set_name("Safetensors LoRA")
        lora_filter.add_pattern("*.safetensors")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(lora_filter)
        dialog.set_filters(filters)
        dialog.open(self, None, self._on_lora_selected)

    def _on_lora_selected(self, dialog: Gtk.FileDialog, result):
        try:
            gfile = dialog.open_finish(result)
            if gfile:
                path = gfile.get_path()
                info = inspect_lora(path)
                if info.problem:
                    # Keep whatever LoRA was loaded before.
                    self.status_label.set_label(f"Can't use {os.path.basename(path)}: {info.problem}")
                    return
                self.lora_path = path
                self.lora_btn.set_label(f"LoRA: {os.path.basename(self.lora_path)[:18]}")
                self.lora_scale.get_parent().set_visible(True)
                is_sd15 = info.family == FAMILY_SD15
                self.sd15_base_btn.set_visible(is_sd15)
                if is_sd15:
                    self.status_label.set_label(
                        f"Loaded LoRA: {os.path.basename(path)}. It's for Stable Diffusion 1.5, "
                        "so morphs will use SD 1.5 at 768 px."
                    )
                else:
                    self.status_label.set_label(f"Loaded LoRA: {os.path.basename(path)}")
        except GLib.Error:
            pass

    def _on_sd15_base_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label("Wait for the current morph to finish, or cancel it.")
            return
        dialog = Gtk.FileDialog(title="Select SD 1.5 Base Checkpoint (.safetensors)")
        ckpt_filter = Gtk.FileFilter()
        ckpt_filter.set_name("Safetensors checkpoint")
        ckpt_filter.add_pattern("*.safetensors")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(ckpt_filter)
        dialog.set_filters(filters)
        dialog.open(self, None, self._on_sd15_base_selected)

    def _on_sd15_base_selected(self, dialog: Gtk.FileDialog, result):
        try:
            gfile = dialog.open_finish(result)
            if gfile:
                path = gfile.get_path()
                problem = check_sd15_checkpoint(path)
                if problem:
                    self.status_label.set_label(f"Can't use {os.path.basename(path)}: {problem}")
                    return
                self.sd15_base_path = path
                self.sd15_base_btn.set_label(f"SD 1.5 Base: {os.path.basename(path)[:14]}")
                self.status_label.set_label(f"Loaded SD 1.5 base: {os.path.basename(path)}")
        except GLib.Error:
            pass

    def _on_save_clicked(self, _btn):
        if not self.result_image:
            return
        dialog = Gtk.FileDialog(title="Save Morphed Pooltoy", initial_name="pooltoy_morph.png")
        dialog.save(self, None, self._on_file_saved)

    def _on_file_saved(self, dialog: Gtk.FileDialog, result):
        try:
            gfile = dialog.save_finish(result)
            if gfile and self.result_image:
                out_path = gfile.get_path()
                self.result_image.save(out_path, format="PNG")
                self.status_label.set_label(f"Saved morphed image to {out_path}")
        except GLib.Error:
            pass

    def _on_morph_clicked(self, _btn):
        if self.is_busy:
            self._cancel_morph()
            return
        if not self.source_image:
            return

        if self.seed_random_check.get_active():
            self.seed_spin.set_value(random.randint(0, SEED_MAX))
        else:
            self.seed_spin.update()  # commit a value typed without pressing Enter
        seed = int(self.seed_spin.get_value())

        self.is_busy = True
        self.cancel_event = threading.Event()
        self.morph_btn.set_label("Cancel")
        self.morph_btn.remove_css_class("suggested-action")
        self.morph_btn.add_css_class("destructive-action")
        self.save_btn.set_sensitive(False)
        self.progress.set_fraction(0.0)

        bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
        vinyl_style = VINYL_STYLE_KEYS[self.vinyl_dropdown.get_selected()]
        quality = QUALITY_KEYS[self.quality_dropdown.get_selected()]

        params = MorphParams(
            gloss=self.gloss_scale.get_value(),
            inflation=self.inflation_scale.get_value(),
            seam_prominence=self.seam_scale.get_value(),
            manual_valve=self.valve_switch.get_active(),
            valve_xy=self.input_canvas.valve_xy,
            lora_path=self.lora_path,
            lora_scale=self.lora_scale.get_value(),
            sd15_base=self.sd15_base_path,
            bg_mode=bg_mode,
            vinyl_style=vinyl_style,
            tint_rgb=self._get_selected_tint_rgb(),
            seed=seed,
            steps=QUALITY_STEPS[quality],
        )

        src_copy = self.source_image.copy()
        thread = threading.Thread(
            target=self._worker_morph, args=(src_copy, params, self.cancel_event), daemon=True
        )
        thread.start()

    def _cancel_morph(self):
        if self.cancel_event is None or self.cancel_event.is_set():
            return
        self.cancel_event.set()
        self.morph_btn.set_sensitive(False)
        self.morph_btn.set_label("Cancelling...")
        self.status_label.set_label("Cancelling after the current step...")

    def _worker_morph(
        self, src_img: Image.Image, params: MorphParams, cancel_event: threading.Event
    ):
        def update_status(msg: str):
            if not cancel_event.is_set():
                GLib.idle_add(self.status_label.set_label, msg)

        def update_step(step: int, total: int):
            if cancel_event.is_set():
                return
            frac = step / float(total)
            GLib.idle_add(self.progress.set_fraction, frac)
            GLib.idle_add(
                self.status_label.set_label, f"Morphing vinyl surface... step {step}/{total}"
            )

        try:
            out_img = self.engine.morph(
                src_img,
                params,
                status_cb=update_status,
                step_cb=update_step,
                cancel_event=cancel_event,
            )
            GLib.idle_add(self._on_morph_complete, out_img, params, None)
        except MorphCancelled:
            GLib.idle_add(self._on_morph_complete, None, params, "cancelled")
        except Exception as exc:
            GLib.idle_add(self._on_morph_complete, None, params, str(exc))

    def _on_morph_complete(
        self, out_img: Optional[Image.Image], params: MorphParams, err: Optional[str]
    ):
        self.is_busy = False
        self.cancel_event = None
        self.morph_btn.set_label("Morph!")
        self.morph_btn.remove_css_class("destructive-action")
        self.morph_btn.add_css_class("suggested-action")
        self.morph_btn.set_sensitive(True)
        # A cancelled or failed run leaves the previous result (if any) exportable.
        self.save_btn.set_sensitive(self.result_image is not None)

        if err == "cancelled":
            self.status_label.set_label("Morph cancelled.")
            self.progress.set_fraction(0.0)
            return
        if err:
            self.status_label.set_label(f"Error: {err}")
            self.progress.set_fraction(0.0)
            return

        if out_img:
            self.result_image = out_img
            self.output_canvas.set_result(
                out_img, is_transparent=(params.bg_mode == "transparent")
            )
            self.save_btn.set_sensitive(True)
            self.progress.set_fraction(1.0)
            self.status_label.set_label(
                f"Morph complete (seed {params.seed}). "
                "Switch 'Background' anytime or click 'Export PNG'."
            )


class InflatoMorphApp(Adw.Application):
    def __init__(self):
        super().__init__(application_id="io.github.gshoe2006.VinylMorph")
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)

    def do_activate(self):
        win = self.props.active_window
        if not win:
            win = InflatoMorphWindow(self)
        win.present()


if __name__ == "__main__":
    app = InflatoMorphApp()
    app.run(None)
