import dataclasses
import io
import json
import os
import random
import threading
from typing import Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk, Pango
from PIL import Image
from PIL.PngImagePlugin import PngInfo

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

VINYL_STYLE_KEYS = ["natural", "tinted", "translucent", "glitter", "metallic", "beachball"]
VINYL_STYLE_LABELS = [
    "Natural Colors (Opaque)",
    "Tinted Opaque PVC",
    "Translucent Clear PVC",
    "Glitter Vinyl",
    "Metallic Foil",
    "Beach-Ball Stripes",
]
TINTABLE_STYLES = ("tinted", "translucent", "glitter", "metallic")

QUALITY_KEYS = ["fast", "balanced", "best"]
QUALITY_LABELS = ["Fast (15 steps)", "Balanced (30 steps)", "Best (45 steps)"]
QUALITY_STEPS = {"fast": 15, "balanced": 30, "best": 45}

VARIATION_COUNTS = [1, 2, 4]

SEED_MAX = 2**32 - 1
LORA_SCALE_MAX = 1.5
BUSY_MESSAGE = "Wait for the current morph to finish, or cancel it."
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
THUMB_SIZE = 72
HISTORY_MAX = 24
GIF_INFLATION_LEVELS = [0.15, 0.35, 0.55, 0.75, 0.95]
GIF_MAX_SIDE = 512
PNG_SETTINGS_KEY = "vinyl-morph"  # PNG text chunk holding how a result was made

CONFIG_DIR = os.path.join(
    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "vinyl-morph"
)
SETTINGS_PATH = os.path.join(CONFIG_DIR, "settings.json")


def pil_to_pixbuf(pil_img: Image.Image) -> GdkPixbuf.Pixbuf:
    buf = io.BytesIO()
    pil_img.convert("RGBA").save(buf, format="PNG")
    loader = GdkPixbuf.PixbufLoader.new_with_type("png")
    loader.write(buf.getvalue())
    loader.close()
    return loader.get_pixbuf()


@dataclasses.dataclass
class Variation:
    image: Image.Image
    cache: object  # backend.CachedMorphLayers
    seed: int
    made_with: Optional[dict] = None  # settings, seed and photo path, for PNG metadata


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
            text = "Click 'Open Photo' or drop a human or animal portrait here"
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
    """Renders the morphed result, drawing an alpha checkerboard when transparent.

    In compare mode the original photo is drawn left of a draggable divider.
    """

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self.show_checkerboard: bool = False
        self.compare_pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self.compare_on: bool = False
        self.divider: float = 0.5
        self._img_rect = (0.0, 0.0, 1.0, 1.0)
        self.set_draw_func(self._on_draw)

        drag = Gtk.GestureDrag.new()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        self.add_controller(drag)
        self._drag_start_x = 0.0

    def clear(self):
        self.pixbuf = None
        self.queue_draw()

    def set_result(self, img: Image.Image, is_transparent: bool):
        self.pixbuf = pil_to_pixbuf(img)
        self.show_checkerboard = is_transparent
        self.queue_draw()

    def set_compare_source(self, img: Optional[Image.Image]):
        self.compare_pixbuf = pil_to_pixbuf(img) if img is not None else None
        self.queue_draw()

    def set_compare(self, enabled: bool):
        self.compare_on = enabled
        self.set_cursor_from_name("col-resize" if enabled else "default")
        self.queue_draw()

    def _move_divider(self, x: float):
        dx, _dy, dw, _dh = self._img_rect
        if dw > 0:
            self.divider = max(0.0, min(1.0, (x - dx) / dw))
            self.queue_draw()

    def _on_drag_begin(self, _gesture, x: float, _y: float):
        self._drag_start_x = x
        if self.compare_on:
            self._move_divider(x)

    def _on_drag_update(self, _gesture, offset_x: float, _offset_y: float):
        if self.compare_on:
            self._move_divider(self._drag_start_x + offset_x)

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
        self._img_rect = (dx, dy, dw, dh)

        if self.show_checkerboard:
            self._draw_checkerboard(cr, dx, dy, dw, dh)

        cr.save()
        cr.translate(dx, dy)
        cr.scale(scale, scale)
        Gdk.cairo_set_source_pixbuf(cr, self.pixbuf, 0, 0)
        cr.paint()
        cr.restore()

        if self.compare_on and self.compare_pixbuf is not None:
            split_x = dx + dw * self.divider
            cw = self.compare_pixbuf.get_width()
            ch = self.compare_pixbuf.get_height()
            cr.save()
            cr.rectangle(dx, dy, split_x - dx, dh)
            cr.clip()
            cr.translate(dx, dy)
            cr.scale(dw / cw, dh / ch)
            Gdk.cairo_set_source_pixbuf(cr, self.compare_pixbuf, 0, 0)
            cr.paint()
            cr.restore()

            cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
            cr.set_line_width(2.0)
            cr.move_to(split_x, dy)
            cr.line_to(split_x, dy + dh)
            cr.stroke()
            cr.arc(split_x, dy + dh / 2, 9, 0, 6.28318)
            cr.fill()

            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            cr.set_font_size(13)
            for text, x in (("Before", split_x - 8), ("After", split_x + 8)):
                ext = cr.text_extents(text)
                tx = x - ext.width if text == "Before" else x
                cr.set_source_rgba(0.0, 0.0, 0.0, 0.55)
                cr.rectangle(tx - 5, dy + 8, ext.width + 10, ext.height + 8)
                cr.fill()
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
                cr.move_to(tx, dy + 12 + ext.height)
                cr.show_text(text)


class InflatoMorphWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application):
        super().__init__(application=app, title="Vinyl-Morph (InflatoMorph)")
        self.set_default_size(1260, 860)

        self.engine = InflatoEngine()
        self.source_image: Optional[Image.Image] = None
        self.result_image: Optional[Image.Image] = None
        self.lora_path: Optional[str] = None
        self.lora_family: Optional[str] = None
        self.sd15_base_path: Optional[str] = None  # None = default Stable Diffusion 1.5
        self.lora_tag_choices: Dict[str, List[str]] = {}  # per LoRA file
        self.source_path: Optional[str] = None
        self.variations: List[Variation] = []
        self.selected_variation = -1
        self.history: List[Tuple[Variation, Optional[Image.Image]]] = []  # (result, its photo)
        self._result_source: Optional[Image.Image] = None
        self._shown_made_with: Optional[dict] = None  # how the result on screen was made
        self._cancellable = False
        self.presets: Dict[str, dict] = {}
        self.is_busy = False
        self.cancel_event: Optional[threading.Event] = None

        self._build_ui()
        self._install_actions()
        self._load_settings()
        self.connect("close-request", self._on_close_request)

    # ------------------------------------------------------------------ UI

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

        self.lora_clear_btn = Gtk.Button.new_from_icon_name("window-close-symbolic")
        self.lora_clear_btn.set_tooltip_text("Stop using this LoRA")
        self.lora_clear_btn.connect("clicked", self._on_lora_clear_clicked)
        self.lora_clear_btn.set_visible(False)  # shown while a LoRA is loaded
        header.pack_start(self.lora_clear_btn)

        self.sd15_base_btn = Gtk.Button(label="SD 1.5 Base: Default")
        self.sd15_base_btn.set_tooltip_text("Choose an SD 1.5 checkpoint to use with SD 1.5 LoRAs")
        self.sd15_base_btn.connect("clicked", self._on_sd15_base_clicked)
        self.sd15_base_btn.set_visible(False)  # shown while an SD 1.5 LoRA is loaded
        header.pack_start(self.sd15_base_btn)

        self.sd15_clear_btn = Gtk.Button.new_from_icon_name("window-close-symbolic")
        self.sd15_clear_btn.set_tooltip_text("Use the default Stable Diffusion 1.5")
        self.sd15_clear_btn.connect("clicked", self._on_sd15_clear_clicked)
        self.sd15_clear_btn.set_visible(False)  # shown while a custom base is chosen
        header.pack_start(self.sd15_clear_btn)

        export_menu = Gio.Menu()
        export_menu.append("Export Before/After…", "win.export-before-after")
        export_menu.append("Make Inflation GIF…", "win.export-gif")
        self.save_btn = Adw.SplitButton(label="Export PNG")
        self.save_btn.set_menu_model(export_menu)
        self.save_btn.set_tooltip_text("Save the result (Ctrl+E)")
        self.save_btn.set_dropdown_tooltip("More ways to export")
        self.save_btn.add_css_class("raised")  # match the header's other text buttons
        self.save_btn.set_sensitive(False)
        self.save_btn.connect("clicked", self._on_save_clicked)
        header.pack_end(self.save_btn)

        self.batch_btn = Gtk.Button(label="Batch Folder…")
        self.batch_btn.set_tooltip_text(
            "Morph every photo in a folder with the current settings"
        )
        self.batch_btn.connect("clicked", self._on_batch_clicked)
        header.pack_end(self.batch_btn)

        self.presets_btn = Gtk.MenuButton(label="Presets")
        self.presets_btn.add_css_class("raised")
        self.presets_btn.set_tooltip_text("Save and apply named groups of settings")
        self.presets_popover = Gtk.Popover()
        self.presets_popover.connect("show", lambda _p: self._rebuild_presets_list())
        presets_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        presets_box.set_margin_top(10)
        presets_box.set_margin_bottom(10)
        presets_box.set_margin_start(10)
        presets_box.set_margin_end(10)
        save_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.preset_name_entry = Gtk.Entry()
        self.preset_name_entry.set_placeholder_text("Preset name")
        self.preset_name_entry.connect("activate", lambda _e: self._on_preset_save())
        preset_save_btn = Gtk.Button(label="Save Current")
        preset_save_btn.connect("clicked", lambda _b: self._on_preset_save())
        save_row.append(self.preset_name_entry)
        save_row.append(preset_save_btn)
        presets_box.append(save_row)
        presets_box.append(Gtk.Separator())
        self.presets_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        presets_box.append(self.presets_list)
        self.presets_popover.set_child(presets_box)
        self.presets_btn.set_popover(self.presets_popover)
        header.pack_end(self.presets_btn)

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
        # Both title rows share a height, so the panels line up even though only
        # the right one has a Compare button.
        title_rows = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.VERTICAL)
        lbl_orig = Gtk.Label(label="Original Photo")
        lbl_orig.add_css_class("title-4")
        title_rows.add_widget(lbl_orig)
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
        morph_title = Gtk.CenterBox()
        lbl_morph = Gtk.Label(label="Morphed Toy")
        lbl_morph.add_css_class("title-4")
        morph_title.set_center_widget(lbl_morph)
        self.compare_btn = Gtk.ToggleButton(label="Compare")
        self.compare_btn.set_tooltip_text("Drag across the result to compare it with the original photo")
        self.compare_btn.set_sensitive(False)
        self.compare_btn.connect("toggled", self._on_compare_toggled)
        morph_title.set_end_widget(self.compare_btn)
        self.history_btn = Gtk.MenuButton(label="History")
        self.history_btn.set_tooltip_text("Results from this session")
        self.history_btn.set_sensitive(False)
        self.history_popover = Gtk.Popover()
        self.history_flow = Gtk.FlowBox()
        self.history_flow.set_selection_mode(Gtk.SelectionMode.NONE)
        self.history_flow.set_max_children_per_line(6)
        self.history_flow.set_column_spacing(6)
        self.history_flow.set_row_spacing(6)
        self.history_flow.set_margin_top(10)
        self.history_flow.set_margin_bottom(10)
        self.history_flow.set_margin_start(10)
        self.history_flow.set_margin_end(10)
        self.history_popover.set_child(self.history_flow)
        self.history_btn.set_popover(self.history_popover)
        morph_title.set_start_widget(self.history_btn)
        title_rows.add_widget(morph_title)
        right_col.append(morph_title)

        right_frame = Gtk.Frame()
        self.output_canvas = OutputPreviewCanvas()
        right_frame.set_child(self.output_canvas)
        right_col.append(right_frame)

        self.var_strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.var_strip.set_halign(Gtk.Align.CENTER)
        self.var_strip.set_visible(False)  # shown when a morph made several variations
        right_col.append(self.var_strip)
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
        self.lora_scale = self._make_slider(
            sliders_row, "LoRA Strength", 0.85, maximum=LORA_SCALE_MAX
        )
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
        valve_box.set_tooltip_text("Off: the valve is placed automatically. On: click the photo to place it.")
        valve_box.append(valve_lbl)
        valve_box.append(self.valve_switch)
        opts_row.append(valve_box)

        upscale_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        upscale_box.set_valign(Gtk.Align.CENTER)
        upscale_lbl = Gtk.Label(label="Upscale:")
        self.upscale_switch = Gtk.Switch()
        self.upscale_switch.set_valign(Gtk.Align.CENTER)
        self.upscale_switch.set_active(True)
        upscale_box.set_tooltip_text(
            "Exports and batch results are enlarged 4× with Real-ESRGAN instead of "
            "stretched (about 30 s extra per export)"
        )
        upscale_box.append(upscale_lbl)
        upscale_box.append(self.upscale_switch)
        opts_row.append(upscale_box)

        detail_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        detail_box.set_valign(Gtk.Align.CENTER)
        detail_lbl = Gtk.Label(label="Detail:")
        self.detail_switch = Gtk.Switch()
        self.detail_switch.set_valign(Gtk.Align.CENTER)
        detail_box.set_tooltip_text(
            "Detail pass: re-render the subject at higher resolution. Helps most when the "
            "subject is small in the photo; takes about 3-4x longer per morph"
        )
        detail_box.append(detail_lbl)
        detail_box.append(self.detail_switch)
        opts_row.append(detail_box)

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

        subject_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        subject_box.set_valign(Gtk.Align.CENTER)
        subject_lbl = Gtk.Label(label="Subject:")
        self.subject_entry = Gtk.Entry()
        self.subject_entry.set_placeholder_text("e.g. white puppy")
        self.subject_entry.set_width_chars(16)
        self.subject_entry.set_tooltip_text("Name what's in the photo so the toy keeps its look")
        subject_box.append(subject_lbl)
        subject_box.append(self.subject_entry)
        gen_row.append(subject_box)

        var_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        var_box.set_valign(Gtk.Align.CENTER)
        var_lbl = Gtk.Label(label="Variations:")
        self.var_dropdown = Gtk.DropDown.new_from_strings([str(n) for n in VARIATION_COUNTS])
        self.var_dropdown.set_selected(0)
        self.var_dropdown.set_tooltip_text("Make several results with different seeds, then pick one")
        var_box.append(var_lbl)
        var_box.append(self.var_dropdown)
        gen_row.append(var_box)

        self.tags_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        tags_lbl = Gtk.Label(label="LoRA Tags:")
        tags_lbl.set_valign(Gtk.Align.START)
        tags_lbl.set_margin_top(2)
        tags_lbl.set_tooltip_text(
            "Tags this LoRA was trained on. Only material, valve, face and shape tags are offered."
        )
        self.tags_flow = Gtk.FlowBox()
        self.tags_flow.set_selection_mode(Gtk.SelectionMode.NONE)
        self.tags_flow.set_max_children_per_line(30)
        self.tags_flow.set_column_spacing(6)
        self.tags_flow.set_row_spacing(6)
        self.tags_flow.set_hexpand(True)
        self.tags_row.append(tags_lbl)
        self.tags_row.append(self.tags_flow)
        self.tags_row.set_visible(False)  # shown while a LoRA with tags is loaded
        rows_box.append(self.tags_row)

        self.morph_btn = Gtk.Button(label="Morph!")
        self.morph_btn.add_css_class("suggested-action")
        self.morph_btn.add_css_class("pill")
        self.morph_btn.set_size_request(148, 68)
        self.morph_btn.set_valign(Gtk.Align.CENTER)
        self.morph_btn.set_sensitive(False)
        self.morph_btn.connect("clicked", self._on_morph_clicked)
        outer_ctrl.append(self.morph_btn)

    @staticmethod
    def _make_slider(
        parent: Gtk.Box, title: str, default: float, maximum: float = 1.0
    ) -> Gtk.Scale:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        box.set_hexpand(True)
        lbl = Gtk.Label(label=title)
        lbl.set_xalign(0.0)
        scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, maximum, 0.05)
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

    # ------------------------------------------------------------ settings

    def _settings_dict(self) -> dict:
        rgba = self.tint_btn.get_rgba()
        return {
            "gloss": self.gloss_scale.get_value(),
            "inflation": self.inflation_scale.get_value(),
            "seam": self.seam_scale.get_value(),
            "lora_scale": self.lora_scale.get_value(),
            "vinyl_style": VINYL_STYLE_KEYS[self.vinyl_dropdown.get_selected()],
            "tint": [rgba.red, rgba.green, rgba.blue],
            "bg_mode": BG_MODE_KEYS[self.bg_dropdown.get_selected()],
            "quality": QUALITY_KEYS[self.quality_dropdown.get_selected()],
            "seed_random": self.seed_random_check.get_active(),
            "seed": int(self.seed_spin.get_value()),
            "subject": self.subject_entry.get_text(),
            "variations": VARIATION_COUNTS[self.var_dropdown.get_selected()],
            "lora_path": self.lora_path,
            "sd15_base_path": self.sd15_base_path,
            "lora_tag_choices": self.lora_tag_choices,
            "upscale": self.upscale_switch.get_active(),
            "detail_pass": self.detail_switch.get_active(),
        }

    def _save_settings(self):
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            tmp_path = SETTINGS_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(dict(self._settings_dict(), presets=self.presets), f, indent=2)
            os.replace(tmp_path, SETTINGS_PATH)
        except OSError:
            pass  # settings are a convenience; never block the app over them

    def _load_settings(self):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(s, dict):
            return
        presets = s.get("presets")
        if isinstance(presets, dict):
            self.presets = {str(k): v for k, v in presets.items() if isinstance(v, dict)}
        if self._apply_settings(s):
            self.status_label.set_label(
                f"Restored your last settings, including LoRA {os.path.basename(self.lora_path)}. "
                "Load a photo to begin."
            )

    def _apply_settings(self, s: dict) -> bool:
        """Applies a settings dict (saved settings, a preset or a PNG's metadata).
        Returns True when it switched to a LoRA."""
        def restore(key, apply):
            if key in s:
                try:
                    apply(s[key])
                except (TypeError, ValueError, KeyError, IndexError):
                    pass

        restore("gloss", lambda v: self.gloss_scale.set_value(float(v)))
        restore("inflation", lambda v: self.inflation_scale.set_value(float(v)))
        restore("seam", lambda v: self.seam_scale.set_value(float(v)))
        restore("lora_scale", lambda v: self.lora_scale.set_value(float(v)))
        restore("vinyl_style", lambda v: self.vinyl_dropdown.set_selected(VINYL_STYLE_KEYS.index(v)))
        def restore_tint(v):
            rgba = Gdk.RGBA()
            rgba.red, rgba.green, rgba.blue, rgba.alpha = float(v[0]), float(v[1]), float(v[2]), 1.0
            self.tint_btn.set_rgba(rgba)

        restore("tint", restore_tint)
        restore("bg_mode", lambda v: self.bg_dropdown.set_selected(BG_MODE_KEYS.index(v)))
        restore("quality", lambda v: self.quality_dropdown.set_selected(QUALITY_KEYS.index(v)))
        restore("seed", lambda v: self.seed_spin.set_value(int(v)))
        restore("seed_random", lambda v: self.seed_random_check.set_active(bool(v)))
        restore("subject", lambda v: self.subject_entry.set_text(str(v)))
        restore("variations", lambda v: self.var_dropdown.set_selected(VARIATION_COUNTS.index(int(v))))
        restore("lora_tag_choices", lambda v: self.lora_tag_choices.update(
            {str(k): [str(t) for t in tags] for k, tags in dict(v).items()}
        ))
        restore("upscale", lambda v: self.upscale_switch.set_active(bool(v)))
        restore("detail_pass", lambda v: self.detail_switch.set_active(bool(v)))

        base = s.get("sd15_base_path")
        if isinstance(base, str) and os.path.isfile(base) and not check_sd15_checkpoint(base):
            self._apply_sd15_base(base, announce=False)
        lora = s.get("lora_path")
        if isinstance(lora, str) and os.path.isfile(lora):
            return self._apply_lora(lora, announce=False)
        if "lora_path" in s and lora is None and self.lora_path is not None:
            self._on_lora_clear_clicked(None)  # the settings were made without a LoRA
        return False

    def _on_close_request(self, _window) -> bool:
        if self.cancel_event is not None:
            self.cancel_event.set()
        self._save_settings()
        return False  # let the window close

    # ------------------------------------------------------------ controls

    def _on_vinyl_style_changed(self, dropdown: Gtk.DropDown, _pspec):
        style_key = VINYL_STYLE_KEYS[dropdown.get_selected()]
        self.tint_btn.set_sensitive(style_key in TINTABLE_STYLES)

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
        self.status_label.set_label(
            "Click the photo where the air valve should go." if active
            else "The air valve will be placed automatically."
        )

    def _on_seed_random_toggled(self, check: Gtk.CheckButton):
        self.seed_spin.set_sensitive(not check.get_active())

    def _on_compare_toggled(self, btn: Gtk.ToggleButton):
        self.output_canvas.set_compare(btn.get_active())

    # ------------------------------------------------------- shortcuts

    def _install_actions(self):
        """Window actions; their keyboard shortcuts are set in InflatoMorphApp."""
        def add(name, callback):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", lambda _a, _p: callback())
            self.add_action(action)

        add("open", lambda: self._on_open_clicked(None))
        add("export", self._on_export_shortcut)
        add("export-before-after", self._on_export_before_after)
        add("export-gif", self._on_export_gif)
        add("morph", self._on_morph_shortcut)
        add("cancel", lambda: self._cancel_morph() if self.is_busy and self._cancellable else None)
        add("paste", self._on_paste_shortcut)

    def _on_morph_shortcut(self):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
        elif self.source_image is not None:
            self._on_morph_clicked(None)

    def _on_export_shortcut(self):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
        elif self.result_image is not None:
            self._on_save_clicked(None)

    def _on_paste_shortcut(self):
        # Ctrl+V in a text field pastes text there instead.
        if isinstance(self.get_focus(), Gtk.Editable) or isinstance(
            getattr(self.get_focus(), "get_parent", lambda: None)(), Gtk.Editable
        ):
            return
        self._paste_photo()

    # --------------------------------------------------------- presets

    def _rebuild_presets_list(self):
        child = self.presets_list.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.presets_list.remove(child)
            child = nxt
        if not self.presets:
            empty = Gtk.Label(label="No presets yet. Name the current settings above to save one.")
            empty.set_wrap(True)
            empty.set_max_width_chars(32)
            empty.add_css_class("dim-label")
            self.presets_list.append(empty)
            return
        for name in sorted(self.presets, key=str.lower):
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            apply_btn = Gtk.Button(label=name)
            apply_btn.set_hexpand(True)
            apply_btn.set_tooltip_text(f"Apply the settings saved as '{name}'")
            apply_btn.connect("clicked", self._on_preset_apply, name)
            delete_btn = Gtk.Button.new_from_icon_name("user-trash-symbolic")
            delete_btn.set_tooltip_text(f"Delete '{name}'")
            delete_btn.connect("clicked", self._on_preset_delete, name)
            row.append(apply_btn)
            row.append(delete_btn)
            self.presets_list.append(row)

    def _on_preset_save(self):
        name = self.preset_name_entry.get_text().strip()
        if not name:
            self.status_label.set_label("Type a name for the preset first.")
            return
        replaced = name in self.presets
        settings = self._settings_dict()
        settings.pop("lora_tag_choices", None)  # kept per LoRA, not per preset
        settings["lora_tags"] = self.lora_tag_choices.get(self.lora_path) if self.lora_path else None
        self.presets[name] = settings
        self.preset_name_entry.set_text("")
        self._rebuild_presets_list()
        self._save_settings()
        self.status_label.set_label(f"{'Updated' if replaced else 'Saved'} preset '{name}'.")

    def _on_preset_apply(self, _btn, name: str):
        self.presets_popover.popdown()
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        preset = dict(self.presets.get(name, {}))
        tags = preset.pop("lora_tags", None)
        lora = preset.get("lora_path")
        if isinstance(lora, str) and isinstance(tags, list):
            self.lora_tag_choices[lora] = [str(t) for t in tags]
        self._apply_settings(preset)
        missing = isinstance(lora, str) and not os.path.isfile(lora)
        self.status_label.set_label(
            f"Applied preset '{name}'."
            + (f" Its LoRA {os.path.basename(lora)} wasn't found." if missing else "")
        )

    def _on_preset_delete(self, _btn, name: str):
        self.presets.pop(name, None)
        self._rebuild_presets_list()
        self._save_settings()
        self.status_label.set_label(f"Deleted preset '{name}'.")

    # -------------------------------------------------------------- photos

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
            self.status_label.set_label(BUSY_MESSAGE)
            return False
        try:
            opened = Image.open(path)
            made_with = opened.info.get(PNG_SETTINGS_KEY)
            image = opened.convert("RGB")
        except (OSError, ValueError):
            self.status_label.set_label(f"Not an image Vinyl-Morph can open: {os.path.basename(path)}")
            return False
        if made_with:
            return self._restore_from_result(path, made_with)
        self.source_path = path
        return self._set_source_image(image, os.path.basename(path))

    def _restore_from_result(self, path: str, made_with: str) -> bool:
        """A Vinyl-Morph export was opened: restore the settings it was made
        with, and its original photo when that file still exists."""
        try:
            settings = json.loads(made_with)
            if not isinstance(settings, dict):
                raise ValueError
        except ValueError:
            self.status_label.set_label(f"{os.path.basename(path)} has unreadable Vinyl-Morph settings.")
            return False
        self._apply_settings(settings)
        self.seed_random_check.set_active(False)  # reuse the exact seed
        source = settings.get("source_path")
        if isinstance(source, str) and os.path.isfile(source) and self._load_source_photo(source):
            self.status_label.set_label(
                f"Restored the settings {os.path.basename(path)} was made with (seed "
                f"{settings.get('seed')}) and its photo {os.path.basename(source)}."
            )
        else:
            self.status_label.set_label(
                f"Restored the settings {os.path.basename(path)} was made with (seed "
                f"{settings.get('seed')}). Open the original photo to morph it again."
            )
        return True

    def _set_source_image(self, image: Image.Image, label: str) -> bool:
        self.source_image = image
        self._result_source = None
        self._shown_made_with = None
        self.engine.clear_cache()
        self.result_image = None
        self.output_canvas.clear()
        self.output_canvas.set_compare_source(image)
        self.compare_btn.set_active(False)
        self.compare_btn.set_sensitive(False)
        self._clear_variations()
        self.save_btn.set_sensitive(False)
        self.input_canvas.set_pil_image(self.source_image)
        self.morph_btn.set_sensitive(True)
        self.status_label.set_label(f"Loaded: {label}")
        return True

    def _paste_photo(self):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        clipboard = self.get_clipboard()
        formats = clipboard.get_formats()
        if formats.contain_gtype(Gdk.FileList.__gtype__):
            clipboard.read_value_async(Gdk.FileList.__gtype__, GLib.PRIORITY_DEFAULT, None,
                                       self._on_paste_files)
        elif formats.contain_gtype(Gdk.Texture.__gtype__):
            clipboard.read_texture_async(None, self._on_paste_texture)
        else:
            self.status_label.set_label("The clipboard has no image or photo file to paste.")

    def _on_paste_texture(self, clipboard, result):
        try:
            texture = clipboard.read_texture_finish(result)
        except GLib.Error:
            texture = None
        if texture is None:
            self.status_label.set_label("Couldn't read the image on the clipboard.")
            return
        try:
            image = Image.open(io.BytesIO(texture.save_to_png_bytes().get_data())).convert("RGB")
        except (OSError, ValueError):
            self.status_label.set_label("Couldn't read the image on the clipboard.")
            return
        self.source_path = None
        self._set_source_image(image, "pasted image")

    def _on_paste_files(self, clipboard, result):
        try:
            files = clipboard.read_value_finish(result).get_files()
        except GLib.Error:
            files = []
        if files and files[0].get_path():
            self._load_source_photo(files[0].get_path())
        else:
            self.status_label.set_label("Paste a photo file from your computer.")

    # --------------------------------------------------------------- LoRAs

    def _on_lora_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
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
                self._apply_lora(gfile.get_path(), announce=True)
        except GLib.Error:
            pass

    def _apply_lora(self, path: str, announce: bool) -> bool:
        info = inspect_lora(path)
        if info.problem:
            # Keep whatever LoRA was loaded before.
            if announce:
                self.status_label.set_label(f"Can't use {os.path.basename(path)}: {info.problem}")
            return False
        self.lora_path = path
        self.lora_family = info.family
        self.lora_btn.set_label(f"LoRA: {os.path.basename(self.lora_path)[:18]}")
        self.lora_clear_btn.set_visible(True)
        self.lora_scale.get_parent().set_visible(True)
        is_sd15 = info.family == FAMILY_SD15
        self.sd15_base_btn.set_visible(is_sd15)
        self.sd15_clear_btn.set_visible(is_sd15 and self.sd15_base_path is not None)
        self._rebuild_tag_toggles(info)
        if announce:
            if is_sd15:
                self.status_label.set_label(
                    f"Loaded LoRA: {os.path.basename(path)}. It's for Stable Diffusion 1.5, "
                    "so morphs will use SD 1.5 at 768 px."
                )
            else:
                self.status_label.set_label(f"Loaded LoRA: {os.path.basename(path)}")
        return True

    def _on_lora_clear_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        name = os.path.basename(self.lora_path or "")
        self.lora_path = None
        self.lora_family = None
        self.lora_btn.set_label("Load Pooltoy LoRA (Optional)")
        self.lora_clear_btn.set_visible(False)
        self.lora_scale.get_parent().set_visible(False)
        self.sd15_base_btn.set_visible(False)
        self.sd15_clear_btn.set_visible(False)
        self._clear_tag_toggles()
        self.status_label.set_label(f"Stopped using LoRA {name}. Morphs will use SDXL.")

    def _clear_tag_toggles(self):
        child = self.tags_flow.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.tags_flow.remove(child)
            child = nxt
        self.tags_row.set_visible(False)

    def _rebuild_tag_toggles(self, info):
        self._clear_tag_toggles()

        defaults = info.tags[len(info.trigger):]
        chosen = self.lora_tag_choices.get(self.lora_path, defaults)
        for tag in info.trigger:
            check = Gtk.CheckButton(label=tag)
            check.set_active(True)
            check.set_sensitive(False)
            check.set_tooltip_text("Trigger word: always used with this LoRA")
            self.tags_flow.append(check)
        for tag in info.available:
            check = Gtk.CheckButton(label=tag)
            check.set_active(tag in chosen)
            check.connect("toggled", self._on_tag_toggled, tag)
            self.tags_flow.append(check)
        self.tags_row.set_visible(bool(info.trigger or info.available))

    def _on_tag_toggled(self, btn: Gtk.CheckButton, tag: str):
        if self.lora_path is None:
            return
        info = inspect_lora(self.lora_path)
        chosen = list(self.lora_tag_choices.get(self.lora_path, info.tags[len(info.trigger):]))
        if btn.get_active() and tag not in chosen:
            chosen.append(tag)
        elif not btn.get_active() and tag in chosen:
            chosen.remove(tag)
        self.lora_tag_choices[self.lora_path] = chosen

    def _on_sd15_base_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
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
                self._apply_sd15_base(path, announce=True)
        except GLib.Error:
            pass

    def _apply_sd15_base(self, path: str, announce: bool):
        self.sd15_base_path = path
        self.sd15_base_btn.set_label(f"SD 1.5 Base: {os.path.basename(path)[:14]}")
        self.sd15_clear_btn.set_visible(self.lora_family == FAMILY_SD15)
        if announce:
            self.status_label.set_label(f"Loaded SD 1.5 base: {os.path.basename(path)}")

    def _on_sd15_clear_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        self.sd15_base_path = None
        self.sd15_base_btn.set_label("SD 1.5 Base: Default")
        self.sd15_clear_btn.set_visible(False)
        self.status_label.set_label("SD 1.5 morphs will use the default Stable Diffusion 1.5.")

    # -------------------------------------------------------------- export

    def _made_with(self, seed: int, source_path: Optional[str]) -> dict:
        return dict(self._settings_dict(), seed=seed, source_path=source_path)

    def _png_info(self) -> PngInfo:
        """Metadata for exporting the result on screen: the settings it was
        made with (not whatever the controls show now)."""
        made_with = self._shown_made_with or self._made_with(
            int(self.seed_spin.get_value()), self.source_path)
        info = PngInfo()
        info.add_text(PNG_SETTINGS_KEY, json.dumps(made_with))
        return info

    def _ask_save_path(self, title: str, name: str, on_path, needs_result: bool = True):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        if needs_result and not self.result_image:
            self.status_label.set_label("Morph a photo first.")
            return
        dialog = Gtk.FileDialog(title=title, initial_name=name)

        def done(d, result):
            try:
                gfile = d.save_finish(result)
            except GLib.Error:
                return
            if gfile and gfile.get_path():
                on_path(gfile.get_path())

        dialog.save(self, None, done)

    def _on_save_clicked(self, _btn):
        self._ask_save_path("Save Morphed Pooltoy", "pooltoy_morph.png",
                            lambda path: self._start_export(path, side_by_side=False))

    def _on_export_before_after(self):
        self._ask_save_path("Save Before/After Image", "pooltoy_before_after.png",
                            lambda path: self._start_export(path, side_by_side=True))

    def _start_export(self, path: str, side_by_side: bool):
        bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
        upscale = self.upscale_switch.get_active()
        before = self.output_canvas_source if side_by_side else None
        png_info = self._png_info()
        fallback = self.result_image
        self._enter_busy(cancellable=False, label="Exporting...")

        def work():
            try:
                image = self.engine.export_image(
                    bg_mode, upscale,
                    status_cb=lambda m: GLib.idle_add(self.status_label.set_label, m),
                ) or fallback
                if side_by_side and before is not None:
                    image = self._side_by_side(before, image)
                image.save(path, format="PNG", pnginfo=png_info)
                GLib.idle_add(self._on_export_done, f"Saved {path}", None)
            except Exception as exc:
                GLib.idle_add(self._on_export_done, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _side_by_side(before: Image.Image, after: Image.Image) -> Image.Image:
        height = after.height
        before = before.convert("RGB").resize(
            (max(1, round(before.width * height / before.height)), height),
            Image.Resampling.LANCZOS,
        )
        gap = max(8, height // 100)
        after_rgb = after.convert("RGBA")
        canvas = Image.new("RGB", (before.width + gap + after.width, height), (24, 24, 28))
        canvas.paste(before, (0, 0))
        canvas.paste(after_rgb, (before.width + gap, 0), after_rgb)
        return canvas

    def _on_export_done(self, message: Optional[str], err: Optional[str]):
        self._leave_busy()
        self.status_label.set_label(message if message else f"Export failed: {err}")

    def _on_export_gif(self):
        if self.source_image is None:
            self.status_label.set_label("Open a photo first.")
            return
        self._ask_save_path("Save Inflation GIF", "pooltoy_inflation.gif", self._start_gif,
                            needs_result=False)

    def _start_gif(self, path: str):
        # Animate the result on screen: reuse its seed rather than drawing a new one.
        self.seed_spin.update()
        seed = int(self.seed_spin.get_value())
        base = self._collect_params(seed)
        if base.bg_mode == "transparent":
            base = dataclasses.replace(base, bg_mode="studio")  # GIFs have no soft alpha
        frames_params = [dataclasses.replace(base, inflation=v) for v in GIF_INFLATION_LEVELS]
        saved_cache = self.engine.get_cache()
        src = self.source_image.copy()
        self._enter_busy()
        cancel_event = self.cancel_event
        count = len(frames_params)

        def work():
            frames = []
            try:
                for idx, params in enumerate(frames_params):
                    def step(s, t, idx=idx):
                        if not cancel_event.is_set():
                            GLib.idle_add(self.progress.set_fraction, (idx + s / float(t)) / count)
                            GLib.idle_add(self.status_label.set_label,
                                          f"Inflation GIF frame {idx + 1}/{count}: step {s}/{t}")
                    frame = self.engine.morph(src, params, step_cb=step, cancel_event=cancel_event)
                    frame = frame.convert("RGB")
                    frame.thumbnail((GIF_MAX_SIDE, GIF_MAX_SIDE))
                    frames.append(frame)
                sequence = frames + frames[-2:0:-1]  # inflate, then deflate
                durations = [300] * len(sequence)
                durations[len(frames) - 1] = 900     # hold at full inflation
                paletted = [f.convert("P", palette=Image.Palette.ADAPTIVE) for f in sequence]
                paletted[0].save(path, save_all=True, append_images=paletted[1:],
                                 duration=durations, loop=0, disposal=2)
                msg, err = f"Saved inflation GIF ({len(frames)} frames, seed {seed}) to {path}", None
            except MorphCancelled:
                msg, err = "Inflation GIF cancelled.", None
            except Exception as exc:
                msg, err = None, str(exc)
            finally:
                self.engine.set_cache(saved_cache)  # keep the result on screen selected
            GLib.idle_add(self._on_export_done, msg, err)

        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------- busy state

    def _collect_params(self, seed: int) -> MorphParams:
        quality = QUALITY_KEYS[self.quality_dropdown.get_selected()]
        return MorphParams(
            gloss=self.gloss_scale.get_value(),
            inflation=self.inflation_scale.get_value(),
            seam_prominence=self.seam_scale.get_value(),
            manual_valve=self.valve_switch.get_active(),
            valve_xy=self.input_canvas.valve_xy,
            lora_path=self.lora_path,
            lora_scale=self.lora_scale.get_value(),
            sd15_base=self.sd15_base_path,
            lora_tags=self.lora_tag_choices.get(self.lora_path) if self.lora_path else None,
            bg_mode=BG_MODE_KEYS[self.bg_dropdown.get_selected()],
            vinyl_style=VINYL_STYLE_KEYS[self.vinyl_dropdown.get_selected()],
            tint_rgb=self._get_selected_tint_rgb(),
            seed=seed,
            steps=QUALITY_STEPS[quality],
            subject=self.subject_entry.get_text().strip(),
            detail_pass=self.detail_switch.get_active(),
        )

    def _next_seed(self) -> int:
        if self.seed_random_check.get_active():
            self.seed_spin.set_value(random.randint(0, SEED_MAX))
        else:
            self.seed_spin.update()  # commit a value typed without pressing Enter
        return int(self.seed_spin.get_value())

    def _enter_busy(self, cancellable: bool = True, label: str = "Cancel"):
        self.is_busy = True
        self._cancellable = cancellable
        self.cancel_event = threading.Event()
        self.morph_btn.set_label(label)
        self.morph_btn.remove_css_class("suggested-action")
        if cancellable:
            self.morph_btn.add_css_class("destructive-action")
        self.morph_btn.set_sensitive(cancellable)
        self.save_btn.set_sensitive(False)
        self.progress.set_fraction(0.0)

    def _leave_busy(self):
        self.is_busy = False
        self.cancel_event = None
        self.morph_btn.set_label("Morph!")
        self.morph_btn.remove_css_class("destructive-action")
        self.morph_btn.add_css_class("suggested-action")
        self.morph_btn.set_sensitive(self.source_image is not None)
        # A cancelled or failed run leaves the previous result (if any) exportable.
        self.save_btn.set_sensitive(self.result_image is not None)
        self.compare_btn.set_sensitive(self.result_image is not None)

    def _cancel_morph(self):
        if self.cancel_event is None or self.cancel_event.is_set():
            return
        self.cancel_event.set()
        self.morph_btn.set_sensitive(False)
        self.morph_btn.set_label("Cancelling...")
        self.status_label.set_label("Cancelling after the current step...")

    @property
    def output_canvas_source(self) -> Optional[Image.Image]:
        return self._result_source if self._result_source is not None else self.source_image

    def _show_result(self, img: Image.Image, bg_mode: str, source: Optional[Image.Image] = None):
        self._result_source = source
        self.result_image = img
        self.output_canvas.set_result(img, is_transparent=(bg_mode == "transparent"))
        self.compare_btn.set_sensitive(True)

    # ------------------------------------------------------ morph + variations

    def _on_morph_clicked(self, _btn):
        if self.is_busy:
            self._cancel_morph()
            return
        if not self.source_image:
            return

        first_seed = self._next_seed()
        count = VARIATION_COUNTS[self.var_dropdown.get_selected()]
        params_list = [
            self._collect_params((first_seed + i) % (SEED_MAX + 1)) for i in range(count)
        ]
        self._run_made_with = self._made_with(first_seed, self.source_path)
        self._clear_variations()
        self._enter_busy()
        # A batch may have pointed Compare at one of its photos.
        self.output_canvas.set_compare_source(self.source_image)

        src_copy = self.source_image.copy()
        thread = threading.Thread(
            target=self._worker_morph, args=(src_copy, params_list, self.cancel_event), daemon=True
        )
        thread.start()

    def _worker_morph(
        self, src_img: Image.Image, params_list: List[MorphParams], cancel_event: threading.Event
    ):
        count = len(params_list)
        for idx, params in enumerate(params_list):
            prefix = f"Variation {idx + 1}/{count}: " if count > 1 else ""

            def update_status(msg: str, prefix=prefix):
                if not cancel_event.is_set():
                    GLib.idle_add(self.status_label.set_label, prefix + msg)

            def update_step(step: int, total: int, idx=idx, prefix=prefix):
                if cancel_event.is_set():
                    return
                GLib.idle_add(self.progress.set_fraction, (idx + step / float(total)) / count)
                GLib.idle_add(
                    self.status_label.set_label,
                    f"{prefix}Morphing vinyl surface... step {step}/{total}",
                )

            try:
                out_img = self.engine.morph(
                    src_img,
                    params,
                    status_cb=update_status,
                    step_cb=update_step,
                    cancel_event=cancel_event,
                )
            except MorphCancelled:
                GLib.idle_add(self._on_morph_complete, params_list, "cancelled")
                return
            except Exception as exc:
                GLib.idle_add(self._on_morph_complete, params_list, str(exc))
                return
            cache = self.engine.get_cache()
            GLib.idle_add(
                self._on_variation_done, Variation(out_img, cache, params.seed), params, count
            )
        GLib.idle_add(self._on_morph_complete, params_list, None)

    def _on_variation_done(self, variation: Variation, params: MorphParams, count: int):
        if variation.made_with is None:
            variation.made_with = dict(getattr(self, "_run_made_with", None) or
                                       self._made_with(variation.seed, self.source_path),
                                       seed=variation.seed)
        self.variations.append(variation)
        self._add_history(variation, self.source_image)
        index = len(self.variations) - 1
        if count > 1:  # the count this run started with, not the dropdown now
            self._add_variation_thumb(index)
        if index == 0:
            self._select_variation(0, bg_mode=params.bg_mode)

    def _add_variation_thumb(self, index: int):
        variation = self.variations[index]
        thumb = variation.image.copy()
        thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
        picture = Gtk.Picture.new_for_paintable(Gdk.Texture.new_for_pixbuf(pil_to_pixbuf(thumb)))
        picture.set_size_request(THUMB_SIZE, THUMB_SIZE)
        btn = Gtk.ToggleButton()
        btn.set_child(picture)
        btn.set_tooltip_text(f"Variation {index + 1} (seed {variation.seed})")
        first = self.var_strip.get_first_child()
        if first is not None:
            btn.set_group(first)
        btn.connect("toggled", self._on_variation_thumb_toggled, index)
        self.var_strip.append(btn)
        self.var_strip.set_visible(True)
        if index == self.selected_variation:
            btn.set_active(True)

    def _on_variation_thumb_toggled(self, btn: Gtk.ToggleButton, index: int):
        if btn.get_active() and index != self.selected_variation:
            self._select_variation(index)

    def _select_variation(self, index: int, bg_mode: Optional[str] = None):
        variation = self.variations[index]
        self.selected_variation = index
        bg_mode = bg_mode or BG_MODE_KEYS[self.bg_dropdown.get_selected()]
        image = variation.image
        if not self.is_busy:
            # Background switching and Export work on the selected variation.
            self.engine.set_cache(variation.cache)
            image = self.engine.recomposite_cached(bg_mode) or variation.image
        self._show_result(image, bg_mode)
        self._shown_made_with = variation.made_with
        self.seed_spin.set_value(variation.seed)
        thumb = self.var_strip.get_first_child()
        i = 0
        while thumb is not None:
            if i == index and not thumb.get_active():
                thumb.set_active(True)
            thumb = thumb.get_next_sibling()
            i += 1
        if len(self.variations) > 1 and not self.is_busy:
            self.save_btn.set_sensitive(True)
            self.status_label.set_label(
                f"Showing variation {index + 1} (seed {variation.seed}). "
                "Untick Random to reuse this seed."
            )

    def _add_history(self, variation: Variation, source: Optional[Image.Image]):
        self.history.append((variation, source))
        if len(self.history) > HISTORY_MAX:
            self.history.pop(0)
        self._rebuild_history()

    def _rebuild_history(self):
        child = self.history_flow.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.history_flow.remove(child)
            child = nxt
        for index in range(len(self.history) - 1, -1, -1):  # newest first
            variation, _source = self.history[index]
            thumb = variation.image.copy()
            thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
            picture = Gtk.Picture.new_for_paintable(Gdk.Texture.new_for_pixbuf(pil_to_pixbuf(thumb)))
            picture.set_size_request(THUMB_SIZE, THUMB_SIZE)
            btn = Gtk.Button()
            btn.set_child(picture)
            btn.set_tooltip_text(f"Seed {variation.seed}")
            btn.connect("clicked", self._on_history_clicked, index)
            self.history_flow.append(btn)
        self.history_btn.set_sensitive(bool(self.history))

    def _on_history_clicked(self, _btn, index: int):
        self.history_popover.popdown()
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        variation, source = self.history[index]
        if variation not in self.variations:
            self._clear_variations()
        self.engine.set_cache(variation.cache)
        bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
        image = self.engine.recomposite_cached(bg_mode) or variation.image
        self._show_result(image, bg_mode, source=source)
        self._shown_made_with = variation.made_with
        if source is not None:
            self.output_canvas.set_compare_source(source)
        self.seed_spin.set_value(variation.seed)
        self.save_btn.set_sensitive(True)
        self.status_label.set_label(
            f"Showing an earlier result (seed {variation.seed}). Untick Random to reuse this seed."
        )

    def _clear_variations(self):
        self.variations = []
        self.selected_variation = -1
        child = self.var_strip.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.var_strip.remove(child)
            child = nxt
        self.var_strip.set_visible(False)

    def _on_morph_complete(self, params_list: List[MorphParams], err: Optional[str]):
        self._leave_busy()
        if self.variations and 0 <= self.selected_variation < len(self.variations):
            # Now that no morph is running, point background switching at the
            # variation on screen.
            self._select_variation(self.selected_variation)
        self.save_btn.set_sensitive(self.result_image is not None)
        self._save_settings()

        done = len(self.variations)
        if err == "cancelled":
            self.progress.set_fraction(0.0)
            self.status_label.set_label(
                f"Morph cancelled. Kept {done} finished variation{'s' if done != 1 else ''}."
                if done else "Morph cancelled."
            )
            return
        if err:
            self.progress.set_fraction(0.0)
            self.status_label.set_label(f"Error: {err}")
            return

        self.progress.set_fraction(1.0)
        if len(params_list) > 1:
            self.status_label.set_label(
                f"Made {done} variations. Click one below the result to pick it, then "
                "click 'Export PNG'."
            )
        else:
            self.status_label.set_label(
                f"Morph complete (seed {params_list[0].seed}). "
                "Switch 'Background' anytime or click 'Export PNG'."
            )

    # --------------------------------------------------------------- batch

    def _on_batch_clicked(self, _btn):
        if self.is_busy:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        dialog = Gtk.FileDialog(title="Select a Folder of Photos to Morph")
        dialog.select_folder(self, None, self._on_batch_folder_selected)

    def _on_batch_folder_selected(self, dialog: Gtk.FileDialog, result):
        try:
            gfile = dialog.select_folder_finish(result)
        except GLib.Error:
            return
        if not gfile or not gfile.get_path():
            return
        folder = gfile.get_path()
        photos = sorted(
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.lower().endswith(IMAGE_EXTENSIONS)
            and os.path.isfile(os.path.join(folder, name))
        )
        if not photos:
            self.status_label.set_label(f"No PNG, JPG or WEBP photos in {folder}.")
            return
        out_dir = os.path.join(folder, "vinyl-morph-output")

        base_params = self._collect_params(self._next_seed())
        random_seeds = self.seed_random_check.get_active()
        self._batch_upscale = self.upscale_switch.get_active()
        self._batch_settings = self._settings_dict()
        self._clear_variations()
        self._enter_busy()
        thread = threading.Thread(
            target=self._worker_batch,
            args=(photos, out_dir, base_params, random_seeds, self.cancel_event),
            daemon=True,
        )
        thread.start()

    def _worker_batch(
        self,
        photos: List[str],
        out_dir: str,
        base_params: MorphParams,
        random_seeds: bool,
        cancel_event: threading.Event,
    ):
        saved, failed = 0, []
        count = len(photos)
        last: Optional[Tuple[Image.Image, MorphParams, Image.Image]] = None
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            GLib.idle_add(self._on_batch_complete, 0, [], out_dir, f"Can't create {out_dir}: {exc}", None)
            return

        for idx, path in enumerate(photos):
            name = os.path.basename(path)
            if cancel_event.is_set():
                break
            seed = random.randint(0, SEED_MAX) if random_seeds else base_params.seed
            params = dataclasses.replace(base_params, seed=seed)

            def update_step(step: int, total: int, idx=idx, name=name):
                if cancel_event.is_set():
                    return
                GLib.idle_add(self.progress.set_fraction, (idx + step / float(total)) / count)
                GLib.idle_add(
                    self.status_label.set_label,
                    f"Batch {idx + 1}/{count}: {name} — step {step}/{total}",
                )

            GLib.idle_add(self.status_label.set_label, f"Batch {idx + 1}/{count}: {name}")
            try:
                photo = Image.open(path).convert("RGB")
                out_img = self.engine.morph(
                    photo, params, step_cb=update_step, cancel_event=cancel_event
                )
                stem = os.path.splitext(name)[0]
                if self._batch_upscale:
                    out_img = self.engine.export_image(params.bg_mode, True) or out_img
                info = PngInfo()
                info.add_text(PNG_SETTINGS_KEY, json.dumps(
                    dict(self._batch_settings, seed=seed, source_path=path)))
                out_img.save(os.path.join(out_dir, f"{stem}_pooltoy.png"), format="PNG", pnginfo=info)
                saved += 1
                last = (out_img, params, photo)
                entry = Variation(out_img, self.engine.get_cache(), seed,
                                  dict(self._batch_settings, seed=seed, source_path=path))
                GLib.idle_add(self._add_history, entry, photo)
            except MorphCancelled:
                break
            except Exception as exc:  # keep going with the rest of the folder
                failed.append(f"{name} ({exc})")
        GLib.idle_add(self._on_batch_complete, saved, failed, out_dir, None, last)

    def _on_batch_complete(
        self,
        saved: int,
        failed: List[str],
        out_dir: str,
        err: Optional[str],
        last: Optional[Tuple[Image.Image, MorphParams, Image.Image]],
    ):
        was_cancelled = self.cancel_event is not None and self.cancel_event.is_set()
        if last is not None:
            # Show the last batch result; Compare uses that photo, not the one
            # loaded in the left panel.
            self._show_result(last[0], last[1].bg_mode, source=last[2])
            self.output_canvas.set_compare_source(last[2])
            if self.history:
                self._shown_made_with = self.history[-1][0].made_with
        self._leave_busy()
        self._save_settings()
        if err:
            self.progress.set_fraction(0.0)
            self.status_label.set_label(f"Error: {err}")
            return
        self.progress.set_fraction(1.0 if saved and not was_cancelled else 0.0)
        verb = "Batch cancelled" if was_cancelled else "Batch finished"
        message = f"{verb}: saved {saved} pooltoy{'s' if saved != 1 else ''} to {out_dir}."
        if failed:
            message += f" Couldn't morph {len(failed)}: {', '.join(failed[:3])}"
            if len(failed) > 3:
                message += ", …"
        self.status_label.set_label(message)


SHORTCUTS = {
    "win.open": ["<Control>o"],
    "win.export": ["<Control>e"],
    "win.morph": ["<Control>Return"],
    "win.cancel": ["Escape"],
    "win.paste": ["<Control>v"],
}


class InflatoMorphApp(Adw.Application):
    def __init__(self):
        super().__init__(application_id="io.github.gshoe2006.VinylMorph")
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        for action, accels in SHORTCUTS.items():
            self.set_accels_for_action(action, accels)

    def do_activate(self):
        win = self.props.active_window
        if not win:
            win = InflatoMorphWindow(self)
        win.present()


if __name__ == "__main__":
    app = InflatoMorphApp()
    app.run(None)
