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
import numpy as np
from PIL import Image, ImageDraw

from backend import (
    DEVICE_AUTO,
    FAMILY_SD15,
    OUTPUT_SIZE_GENERATION,
    OUTPUT_SIZE_ORIGINAL,
    QUALITY_STEPS,
    SUBJECT_PRESET_LABELS,
    SUBJECT_PRESETS,
    InflatoEngine,
    MorphCancelled,
    MorphParams,
    check_sd15_checkpoint,
    inspect_lora,
    list_devices,
    read_png_metadata,
    save_png_with_metadata,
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

PRESET_KEYS = ["custom"] + list(SUBJECT_PRESETS)
PRESET_LABELS = ["Custom"] + [SUBJECT_PRESET_LABELS[k] for k in SUBJECT_PRESETS]

OUTPUT_SIZE_KEYS = [OUTPUT_SIZE_ORIGINAL, OUTPUT_SIZE_GENERATION]
OUTPUT_SIZE_LABELS = ["Original photo size", "Generation size (sharper)"]
EDGE_SOFTNESS_MAX = 4.0

VARIATION_COUNTS = [1, 2, 4]
PREVIEW_COUNT = 4

# Mask overlay: the canvas accent blue the valve marker also uses.
MASK_TINT_RGB = (51, 191, 255)
MASK_TINT_ALPHA = 89  # 0.35, as the valve marker fill
MASK_EDIT_SIDE = 1024
BRUSH_SIZE_MIN, BRUSH_SIZE_MAX = 0.01, 0.15

SEED_MAX = 2**32 - 1
LORA_SCALE_MAX = 1.5
BUSY_MESSAGE = "Wait for the current morph to finish, or cancel it."
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
THUMB_SIZE = 72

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
    params: Optional[MorphParams] = None
    preview: bool = False  # a quick draft, rendered small with few steps


def mask_overlay_pixbuf(mask: Image.Image) -> GdkPixbuf.Pixbuf:
    """Tints the subject area of a mask in the canvas accent blue."""
    alpha = np.asarray(mask.convert("L"), dtype=np.uint16)
    h, w = alpha.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = MASK_TINT_RGB
    rgba[..., 3] = (alpha * MASK_TINT_ALPHA // 255).astype(np.uint8)
    return GdkPixbuf.Pixbuf.new_from_bytes(
        GLib.Bytes.new(rgba.tobytes()), GdkPixbuf.Colorspace.RGB, True, 8, w, h, w * 4
    )


class InteractiveImageCanvas(Gtk.DrawingArea):
    """Displays the input image, lets the user click to place the PVC air valve,
    and in mask mode shows the subject mask and paints it with a brush."""

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self.manual_mode: bool = False
        self.valve_xy = (0.72, 0.75)  # Normalized
        self._img_rect = (0.0, 0.0, 1.0, 1.0)
        self._img_size = (1, 1)

        # Mask editing. The mask is kept at most MASK_EDIT_SIDE px on its long
        # side so painting stays quick; the backend resizes it to the morph size.
        self.mask: Optional[Image.Image] = None
        self.mask_mode: bool = False
        self.brush_erase: bool = False
        self.brush_size: float = 0.05  # fraction of the photo's longer side
        self.on_mask_painted = None    # called after each brush stroke
        self.paint_locked = False      # set while a morph or mask load runs
        self._mask_pixbuf: Optional[GdkPixbuf.Pixbuf] = None
        self._pointer: Optional[Tuple[float, float]] = None
        self._drag_origin = (0.0, 0.0)

        self.set_draw_func(self._on_draw)

        click = Gtk.GestureClick.new()
        click.connect("pressed", self._on_click)
        self.add_controller(click)

        drag = Gtk.GestureDrag.new()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        drag.connect("drag-end", self._on_drag_end)
        self.add_controller(drag)

        motion = Gtk.EventControllerMotion.new()
        motion.connect("motion", self._on_motion)
        motion.connect("leave", self._on_leave)
        self.add_controller(motion)

    def set_pil_image(self, img: Image.Image):
        self.pixbuf = pil_to_pixbuf(img)
        self._img_size = img.size
        self.set_mask(None)
        self.queue_draw()

    def set_mask(self, mask: Optional[Image.Image]):
        if mask is not None:
            mask = mask.convert("L")
            scale = MASK_EDIT_SIDE / max(mask.size)
            if scale < 1:
                mask = mask.resize(
                    (max(1, int(mask.width * scale)), max(1, int(mask.height * scale))),
                    Image.Resampling.BILINEAR,
                )
        self.mask = mask
        self._mask_pixbuf = mask_overlay_pixbuf(mask) if mask is not None else None
        self.queue_draw()

    def set_mask_mode(self, enabled: bool):
        self.mask_mode = enabled
        self.set_cursor_from_name("crosshair" if enabled or self.manual_mode else "default")
        self.queue_draw()

    def set_manual_mode(self, enabled: bool):
        self.manual_mode = enabled
        self.set_cursor_from_name("crosshair" if enabled or self.mask_mode else "default")
        self.queue_draw()

    def _to_mask_xy(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        dx, dy, dw, dh = self._img_rect
        if self.mask is None or dw <= 0 or dh <= 0:
            return None
        return ((x - dx) / dw * self.mask.width, (y - dy) / dh * self.mask.height)

    def _paint(self, x: float, y: float):
        if self.paint_locked:
            return
        pt = self._to_mask_xy(x, y)
        if pt is None:
            return
        r = max(1.0, self.brush_size * max(self.mask.size))
        draw = ImageDraw.Draw(self.mask)
        draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=0 if self.brush_erase else 255)
        self._mask_pixbuf = mask_overlay_pixbuf(self.mask)
        self.queue_draw()

    def _on_drag_begin(self, _gesture, x: float, y: float):
        self._drag_origin = (x, y)
        if self.mask_mode:
            self._paint(x, y)

    def _on_drag_update(self, _gesture, offset_x: float, offset_y: float):
        if self.mask_mode:
            x, y = self._drag_origin[0] + offset_x, self._drag_origin[1] + offset_y
            self._pointer = (x, y)
            self._paint(x, y)

    def _on_drag_end(self, _gesture, _offset_x: float, _offset_y: float):
        if self.mask_mode and not self.paint_locked and self.on_mask_painted is not None:
            self.on_mask_painted()

    def _on_motion(self, _controller, x: float, y: float):
        if self.mask_mode:
            self._pointer = (x, y)
            self.queue_draw()

    def _on_leave(self, _controller):
        if self._pointer is not None:
            self._pointer = None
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

        if self.mask_mode and self._mask_pixbuf is not None:
            mw, mh = self._mask_pixbuf.get_width(), self._mask_pixbuf.get_height()
            cr.save()
            cr.translate(dx, dy)
            cr.scale(dw / mw, dh / mh)
            Gdk.cairo_set_source_pixbuf(cr, self._mask_pixbuf, 0, 0)
            cr.paint()
            cr.restore()
            if self._pointer is not None:
                r = self.brush_size * max(dw, dh)
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
                cr.set_line_width(2.0)  # as the Compare divider
                cr.arc(self._pointer[0], self._pointer[1], r, 0, 6.28318)
                cr.stroke()
            return  # the valve marker would hide the mask edge being painted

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
        if self.mask_mode or not self.manual_mode or not self.pixbuf:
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
        self.variations: List[Variation] = []
        self.selected_variation = -1
        self.result_params: Optional[MorphParams] = None  # settings that made result_image
        self.is_busy = False
        self.cancel_event: Optional[threading.Event] = None

        # Cut-out mask for the loaded photo: rembg's, and the one the user painted.
        self.auto_mask: Optional[Image.Image] = None
        self.mask_edited = False  # only a painted mask replaces rembg in the morph
        self.mask_loading = False
        self._processing_rows = None  # (group, rows) of an open Preferences dialog
        self._photo_token = 0  # bumped per photo, so a late mask isn't applied to the next one

        # Preferences (the Settings page).
        self.device_choice = DEVICE_AUTO
        self.low_memory = False
        self.output_size = OUTPUT_SIZE_ORIGINAL
        self.edge_softness = 1.0
        self._applying_preset = False
        self._startup_message: Optional[str] = None

        self._build_ui()
        self._load_settings()
        self.engine.configure(self.device_choice, self.low_memory)
        self.status_label.set_label(self._startup_message or self._ready_message())
        self.connect("close-request", self._on_close_request)

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        toolbar_view = Adw.ToolbarView()
        self.set_content(toolbar_view)

        header = Adw.HeaderBar()
        toolbar_view.add_top_bar(header)

        menu = Gio.Menu()
        menu.append("Preferences", "app.preferences")
        menu_btn = Gtk.MenuButton()
        menu_btn.set_icon_name("open-menu-symbolic")
        menu_btn.set_tooltip_text("Main menu")
        menu_btn.set_menu_model(menu)
        header.pack_end(menu_btn)  # outermost: packed before the other end buttons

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

        self.save_btn = Gtk.Button(label="Export PNG")
        self.save_btn.set_sensitive(False)
        self.save_btn.connect("clicked", self._on_save_clicked)
        header.pack_end(self.save_btn)

        self.batch_btn = Gtk.Button(label="Batch Folder…")
        self.batch_btn.set_tooltip_text(
            "Morph every photo in a folder with the current settings"
        )
        self.batch_btn.connect("clicked", self._on_batch_clicked)
        header.pack_end(self.batch_btn)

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
        # Both title rows share a height, so the panels line up even if their
        # toggle buttons (Edit Mask, Compare) differ in height.
        title_rows = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.VERTICAL)
        orig_title = Gtk.CenterBox()
        lbl_orig = Gtk.Label(label="Original Photo")
        lbl_orig.add_css_class("title-4")
        orig_title.set_center_widget(lbl_orig)
        self.mask_btn = Gtk.ToggleButton(label="Edit Mask")
        self.mask_btn.set_tooltip_text("Show the mask of what gets morphed and paint parts in or out of it")
        self.mask_btn.set_sensitive(False)
        self.mask_btn.connect("toggled", self._on_mask_toggled)
        orig_title.set_end_widget(self.mask_btn)
        title_rows.add_widget(orig_title)
        left_col.append(orig_title)

        left_frame = Gtk.Frame()
        self.input_canvas = InteractiveImageCanvas()
        self.input_canvas.on_mask_painted = self._on_mask_painted
        left_frame.set_child(self.input_canvas)

        drop_target = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop_target.connect("drop", self._on_photo_dropped)
        self.input_canvas.add_controller(drop_target)
        left_col.append(left_frame)

        self.brush_strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.brush_strip.set_halign(Gtk.Align.CENTER)
        self.brush_strip.set_visible(False)  # shown while Edit Mask is on
        self.brush_add_btn = Gtk.ToggleButton(label="Add")
        self.brush_add_btn.set_tooltip_text("Paint parts of the photo into the mask")
        self.brush_add_btn.set_active(True)
        self.brush_erase_btn = Gtk.ToggleButton(label="Erase")
        self.brush_erase_btn.set_tooltip_text("Paint parts of the photo out of the mask")
        self.brush_erase_btn.set_group(self.brush_add_btn)
        self.brush_erase_btn.connect("toggled", self._on_brush_mode_toggled)
        brush_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        brush_box.set_valign(Gtk.Align.CENTER)
        brush_lbl = Gtk.Label(label="Brush:")
        self.brush_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, BRUSH_SIZE_MIN, BRUSH_SIZE_MAX, 0.01
        )
        self.brush_scale.set_value(self.input_canvas.brush_size)
        self.brush_scale.set_draw_value(False)
        self.brush_scale.set_size_request(120, -1)
        self.brush_scale.set_tooltip_text("Brush size")
        self.brush_scale.connect("value-changed", self._on_brush_size_changed)
        brush_box.append(brush_lbl)
        brush_box.append(self.brush_scale)
        mask_reset_btn = Gtk.Button(label="Reset")
        mask_reset_btn.set_tooltip_text("Go back to the automatic mask")
        mask_reset_btn.connect("clicked", self._on_mask_reset_clicked)
        for widget in (self.brush_add_btn, self.brush_erase_btn, brush_box, mask_reset_btn):
            self.brush_strip.append(widget)
        left_col.append(self.brush_strip)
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
        self.status_label = Gtk.Label(label=self._ready_message())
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
        self.inflation_scale = self._make_slider(sliders_row, "Puffiness", 0.75)
        self.inflation_scale.set_tooltip_text(
            "How rounded and inflated the toy is. Lower keeps small details like beaks and eyes."
        )
        self.vinyl_strength_scale = self._make_slider(sliders_row, "Vinyl Strength", 0.75)
        self.vinyl_strength_scale.set_tooltip_text(
            "How much of the photo is repainted as vinyl. Higher is glossier but less like the photo."
        )
        for scale in (self.inflation_scale, self.vinyl_strength_scale):
            scale.connect("value-changed", self._on_shape_slider_changed)
        self.seam_scale = self._make_slider(sliders_row, "Seam Prominence", 0.70)
        self.lora_scale = self._make_slider(
            sliders_row, "LoRA Strength", 0.85, maximum=LORA_SCALE_MAX
        )
        self.lora_scale.get_parent().set_visible(False)  # shown once a LoRA is loaded
        rows_box.append(sliders_row)

        opts_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=20)
        rows_box.append(opts_row)

        preset_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        preset_box.set_valign(Gtk.Align.CENTER)
        preset_lbl = Gtk.Label(label="Preset:")
        self.preset_dropdown = Gtk.DropDown.new_from_strings(PRESET_LABELS)
        self.preset_dropdown.set_selected(0)
        self.preset_dropdown.set_tooltip_text("Set Puffiness and Vinyl Strength for a kind of subject")
        self.preset_dropdown.connect("notify::selected", self._on_preset_changed)
        preset_box.append(preset_lbl)
        preset_box.append(self.preset_dropdown)
        opts_row.append(preset_box)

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
        self.morph_btn.set_sensitive(False)
        self.morph_btn.connect("clicked", self._on_morph_clicked)

        self.preview_btn = Gtk.Button(label="Quick Preview")
        self.preview_btn.set_tooltip_text(
            f"Make {PREVIEW_COUNT} small, fast drafts with different seeds. "
            "Pick one, then click Morph! to render it at full quality."
        )
        self.preview_btn.set_sensitive(False)
        self.preview_btn.connect("clicked", self._on_preview_clicked)

        action_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        action_box.set_valign(Gtk.Align.CENTER)
        action_box.append(self.morph_btn)
        action_box.append(self.preview_btn)
        outer_ctrl.append(action_box)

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
            "vinyl_strength": self.vinyl_strength_scale.get_value(),
            "preset": PRESET_KEYS[self.preset_dropdown.get_selected()],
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
            "device": self.device_choice,
            "low_memory": self.low_memory,
            "output_size": self.output_size,
            "edge_softness": self.edge_softness,
        }

    def _save_settings(self):
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            tmp_path = SETTINGS_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._settings_dict(), f, indent=2)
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

        def restore(key, apply):
            if key in s:
                try:
                    apply(s[key])
                except (TypeError, ValueError, KeyError, IndexError):
                    pass

        restore("gloss", lambda v: self.gloss_scale.set_value(float(v)))
        restore("inflation", lambda v: self.inflation_scale.set_value(float(v)))
        restore("vinyl_strength", lambda v: self.vinyl_strength_scale.set_value(float(v)))
        # After the sliders: moving them sets the preset to Custom.
        restore("preset", lambda v: self._set_preset_silently(PRESET_KEYS.index(v)))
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
        known_devices = {key for key, _ in list_devices()}
        # A GPU saved on another machine falls back to Automatic.
        restore("device", lambda v: setattr(
            self, "device_choice", v if v in known_devices else DEVICE_AUTO
        ))
        restore("low_memory", lambda v: setattr(self, "low_memory", bool(v)))
        restore("output_size", lambda v: setattr(
            self, "output_size", OUTPUT_SIZE_KEYS[OUTPUT_SIZE_KEYS.index(v)]
        ))
        restore("edge_softness", lambda v: setattr(
            self, "edge_softness", max(0.0, min(EDGE_SOFTNESS_MAX, float(v)))
        ))

        base = s.get("sd15_base_path")
        if isinstance(base, str) and os.path.isfile(base) and not check_sd15_checkpoint(base):
            self._apply_sd15_base(base, announce=False)
        lora = s.get("lora_path")
        if isinstance(lora, str) and os.path.isfile(lora):
            self._apply_lora(lora, announce=False)
            self._startup_message = (
                f"Restored your last settings, including LoRA {os.path.basename(lora)}. "
                "Load a photo to begin."
            )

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
        recomposited = self._recomposite(bg_mode)
        if recomposited is not None:
            self.result_image = recomposited
            if self.result_params is not None:
                self.result_params = dataclasses.replace(self.result_params, bg_mode=bg_mode)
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

    def _on_compare_toggled(self, btn: Gtk.ToggleButton):
        self.output_canvas.set_compare(btn.get_active())

    def _ready_message(self) -> str:
        return f"Backend ready ({self.engine.device_label()}). Load a photo to begin."

    # ------------------------------------------------------------ presets

    def _set_preset_silently(self, index: int):
        self._applying_preset = True
        try:
            self.preset_dropdown.set_selected(index)
        finally:
            self._applying_preset = False

    def _on_preset_changed(self, dropdown: Gtk.DropDown, _pspec):
        if self._applying_preset:
            return
        key = PRESET_KEYS[dropdown.get_selected()]
        if key == "custom":
            return
        puffiness, vinyl_strength = SUBJECT_PRESETS[key]
        self._applying_preset = True
        try:
            self.inflation_scale.set_value(puffiness)
            self.vinyl_strength_scale.set_value(vinyl_strength)
        finally:
            self._applying_preset = False

    def _on_shape_slider_changed(self, _scale: Gtk.Scale):
        # Moving Puffiness or Vinyl Strength by hand leaves the preset.
        if not self._applying_preset and self.preset_dropdown.get_selected() != 0:
            self._set_preset_silently(0)

    # --------------------------------------------------------------- mask

    def _on_mask_toggled(self, btn: Gtk.ToggleButton):
        active = btn.get_active()
        self.brush_strip.set_visible(active)
        self.input_canvas.set_mask_mode(active)
        if not active or self.input_canvas.mask is not None or self.source_image is None:
            if active:
                self.status_label.set_label(
                    "Drag on the photo to paint the mask. Blue is what gets morphed."
                )
            elif self.mask_edited:
                self.status_label.set_label(
                    "Morphs of this photo keep using your edited mask. "
                    "Reset it under Edit Mask to go back to the automatic one."
                )
            return
        if self.is_busy:
            btn.set_active(False)
            self.status_label.set_label(BUSY_MESSAGE)
            return
        self.mask_loading = True
        self._sync_work_state()
        btn.set_sensitive(False)
        self.morph_btn.set_sensitive(False)
        self.preview_btn.set_sensitive(False)
        self.status_label.set_label("Finding the subject in the photo...")
        token = self._photo_token
        image = self.source_image.copy()
        threading.Thread(target=self._worker_mask, args=(image, token), daemon=True).start()

    def _worker_mask(self, image: Image.Image, token: int):
        try:
            mask = self.engine.compute_subject_mask(
                image, status_cb=lambda m: GLib.idle_add(self.status_label.set_label, m)
            )
            GLib.idle_add(self._on_mask_ready, mask, token, None)
        except Exception as exc:
            GLib.idle_add(self._on_mask_ready, None, token, str(exc))

    def _on_mask_ready(self, mask: Optional[Image.Image], token: int, err: Optional[str]):
        self.mask_loading = False
        self._sync_work_state()
        has_photo = self.source_image is not None
        self.mask_btn.set_sensitive(has_photo)
        self.morph_btn.set_sensitive(has_photo)
        self.preview_btn.set_sensitive(has_photo)
        if token != self._photo_token:
            return  # a different photo was loaded meanwhile
        if err:
            self.mask_btn.set_active(False)
            self.status_label.set_label(f"Error: couldn't find the subject: {err}")
            return
        self.auto_mask = mask
        self.input_canvas.set_mask(mask)
        self.status_label.set_label(
            "Drag on the photo to paint the mask. Blue is what gets morphed."
        )

    def _on_mask_painted(self):
        self.mask_edited = True
        self.status_label.set_label("Edited the mask. Morphs of this photo use it.")

    def _on_brush_mode_toggled(self, btn: Gtk.ToggleButton):
        self.input_canvas.brush_erase = btn.get_active()

    def _on_brush_size_changed(self, scale: Gtk.Scale):
        self.input_canvas.brush_size = scale.get_value()
        self.input_canvas.queue_draw()

    def _on_mask_reset_clicked(self, _btn):
        if self.auto_mask is not None:
            self.mask_edited = False
            self.input_canvas.set_mask(self.auto_mask)
            self.status_label.set_label("Back to the automatic mask.")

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
        if self.is_busy or self.mask_loading:
            self.status_label.set_label(BUSY_MESSAGE)
            return False
        metadata = read_png_metadata(path) if path.lower().endswith(".png") else None
        if metadata is not None:
            # A Vinyl-Morph result: restore how it was made, keep the current photo.
            self._apply_metadata(metadata)
            self.status_label.set_label(
                f"Restored the settings saved in {os.path.basename(path)}. "
                "Load the original photo to morph it again."
            )
            return True
        try:
            image = Image.open(path).convert("RGB")
        except (OSError, ValueError):
            self.status_label.set_label(f"Not an image Vinyl-Morph can open: {os.path.basename(path)}")
            return False
        self.source_image = image
        self._photo_token += 1
        self.auto_mask = None
        self.mask_edited = False
        self.engine.clear_cache()
        self.result_image = None
        self.result_params = None
        self.output_canvas.clear()
        self.output_canvas.set_compare_source(image)
        self.compare_btn.set_active(False)
        self.compare_btn.set_sensitive(False)
        self._clear_variations()
        self.save_btn.set_sensitive(False)
        self.input_canvas.set_pil_image(self.source_image)  # also clears the mask
        self.mask_btn.set_active(False)
        self.mask_btn.set_sensitive(True)
        self.morph_btn.set_sensitive(True)
        self.preview_btn.set_sensitive(True)
        self.status_label.set_label(f"Loaded: {os.path.basename(path)}")
        return True

    def _apply_metadata(self, md: dict):
        """Sets the controls from the settings saved in a result PNG. Unknown or
        bad values are skipped; Settings-page choices are left alone."""
        def apply(key, fn):
            if key in md:
                try:
                    fn(md[key])
                except (TypeError, ValueError, KeyError, IndexError):
                    pass

        apply("gloss", lambda v: self.gloss_scale.set_value(float(v)))
        apply("inflation", lambda v: self.inflation_scale.set_value(float(v)))
        apply("vinyl_strength", lambda v: self.vinyl_strength_scale.set_value(float(v)))
        self._set_preset_silently(0)
        apply("seam_prominence", lambda v: self.seam_scale.set_value(float(v)))
        apply("lora_scale", lambda v: self.lora_scale.set_value(float(v)))
        apply("vinyl_style", lambda v: self.vinyl_dropdown.set_selected(VINYL_STYLE_KEYS.index(v)))

        def apply_tint(v):
            rgba = Gdk.RGBA()
            rgba.red, rgba.green, rgba.blue = (float(c) / 255.0 for c in v[:3])
            rgba.alpha = 1.0
            self.tint_btn.set_rgba(rgba)

        apply("tint_rgb", apply_tint)
        apply("bg_mode", lambda v: self.bg_dropdown.set_selected(BG_MODE_KEYS.index(v)))

        def apply_steps(v):
            # The quality whose step count is nearest the saved one.
            key = min(QUALITY_KEYS, key=lambda k: abs(QUALITY_STEPS[k] - int(v)))
            self.quality_dropdown.set_selected(QUALITY_KEYS.index(key))

        apply("steps", apply_steps)

        def apply_seed(v):
            if int(v) >= 0:
                self.seed_spin.set_value(int(v))
                self.seed_random_check.set_active(False)  # reuse it, as the result did

        apply("seed", apply_seed)
        apply("subject", lambda v: self.subject_entry.set_text(str(v)))

        def apply_valve(v):
            if md.get("manual_valve"):
                self.input_canvas.valve_xy = (float(v[0]), float(v[1]))
                self.valve_switch.set_active(True)
            else:
                self.valve_switch.set_active(False)

        apply("valve_xy", apply_valve)
        lora = md.get("lora_path")
        if isinstance(lora, str) and os.path.isfile(lora):
            self._apply_lora(lora, announce=False)
            tags = md.get("lora_tags")
            if isinstance(tags, list):
                self.lora_tag_choices[lora] = [str(t) for t in tags]
                info = inspect_lora(lora)
                if not info.problem:
                    self._rebuild_tag_toggles(info)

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
                # The settings travel in the PNG: dropping it back restores them.
                save_png_with_metadata(self.result_image, out_path, self.result_params)
                self.status_label.set_label(f"Saved morphed image to {out_path}")
        except GLib.Error:
            pass
        except OSError as exc:
            self.status_label.set_label(f"Error: couldn't save the image: {exc}")

    # ---------------------------------------------------------- busy state

    def _collect_params(self, seed: int, preview: bool = False) -> MorphParams:
        quality = QUALITY_KEYS[self.quality_dropdown.get_selected()]
        # Only a mask the user painted replaces rembg's own cut-out.
        mask = self.input_canvas.mask if self.mask_edited else None
        return MorphParams(
            gloss=self.gloss_scale.get_value(),
            inflation=self.inflation_scale.get_value(),
            vinyl_strength=self.vinyl_strength_scale.get_value(),
            subject_mask=mask.copy() if mask is not None else None,
            preview=preview,
            output_size=self.output_size,
            edge_softness=self.edge_softness,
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
        )

    def _next_seed(self) -> int:
        if self.seed_random_check.get_active():
            self.seed_spin.set_value(random.randint(0, SEED_MAX))
        else:
            self.seed_spin.update()  # commit a value typed without pressing Enter
        return int(self.seed_spin.get_value())

    def _enter_busy(self):
        self.is_busy = True
        self.cancel_event = threading.Event()
        self.morph_btn.set_label("Cancel")
        self.morph_btn.remove_css_class("suggested-action")
        self.morph_btn.add_css_class("destructive-action")
        self.morph_btn.set_sensitive(True)
        self.save_btn.set_sensitive(False)
        self.preview_btn.set_sensitive(False)
        self.mask_btn.set_sensitive(False)
        self.progress.set_fraction(0.0)
        self._sync_work_state()

    def _leave_busy(self):
        self.is_busy = False
        self.cancel_event = None
        self.morph_btn.set_label("Morph!")
        self.morph_btn.remove_css_class("destructive-action")
        self.morph_btn.add_css_class("suggested-action")
        self.morph_btn.set_sensitive(self.source_image is not None)
        self.preview_btn.set_sensitive(self.source_image is not None)
        self.mask_btn.set_sensitive(self.source_image is not None)
        # A cancelled or failed run leaves the previous result (if any) exportable;
        # a draft isn't worth exporting.
        self.save_btn.set_sensitive(self.result_image is not None and not self._showing_preview())
        self.compare_btn.set_sensitive(self.result_image is not None)
        self._sync_work_state()

    def _sync_work_state(self):
        """Locks what can't change while a morph or mask is being worked on: the
        brush, and the Processing rows of an open Preferences dialog."""
        working = self.is_busy or self.mask_loading
        self.brush_strip.set_sensitive(not working)
        self.input_canvas.paint_locked = working
        if self._processing_rows:
            group, rows = self._processing_rows
            group.set_description(
                "Available once the current task finishes." if working else None
            )
            for row in rows:
                row.set_sensitive(not working)

    def _cancel_morph(self):
        if self.cancel_event is None or self.cancel_event.is_set():
            return
        self.cancel_event.set()
        self.morph_btn.set_sensitive(False)
        self.morph_btn.set_label("Cancelling...")
        self.status_label.set_label("Cancelling after the current step...")

    def _show_result(self, img: Image.Image, bg_mode: str, params: Optional[MorphParams] = None):
        self.result_image = img
        self.result_params = params
        self.output_canvas.set_result(img, is_transparent=(bg_mode == "transparent"))
        self.compare_btn.set_sensitive(True)

    def _showing_preview(self) -> bool:
        return (
            0 <= self.selected_variation < len(self.variations)
            and self.variations[self.selected_variation].preview
        )

    def _recomposite(self, bg_mode: str) -> Optional[Image.Image]:
        """Re-composites the selected result with the current Settings-page output choices."""
        return self.engine.recomposite_cached(
            bg_mode, output_size=self.output_size, edge_softness=self.edge_softness
        )

    # ------------------------------------------------------ morph + variations

    def _on_morph_clicked(self, _btn):
        if self.is_busy:
            self._cancel_morph()
            return
        if self.mask_loading:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        if not self.source_image:
            return

        if self._showing_preview():
            # Render the chosen draft's seed at full quality.
            seed = self.variations[self.selected_variation].seed
            self.seed_spin.set_value(seed)
            params_list = [self._collect_params(seed)]
        else:
            first_seed = self._next_seed()
            count = VARIATION_COUNTS[self.var_dropdown.get_selected()]
            params_list = [
                self._collect_params((first_seed + i) % (SEED_MAX + 1)) for i in range(count)
            ]
        self._start_morph(params_list)

    def _on_preview_clicked(self, _btn):
        if self.is_busy or self.mask_loading:
            self.status_label.set_label(BUSY_MESSAGE)
            return
        if not self.source_image:
            return
        first_seed = self._next_seed()
        params_list = [
            self._collect_params((first_seed + i) % (SEED_MAX + 1), preview=True)
            for i in range(PREVIEW_COUNT)
        ]
        self._start_morph(params_list)

    def _start_morph(self, params_list: List[MorphParams]):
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
            noun = "Draft" if params.preview else "Variation"
            prefix = f"{noun} {idx + 1}/{count}: " if count > 1 else ""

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
            variation = Variation(out_img, cache, params.seed, params, params.preview)
            GLib.idle_add(self._on_variation_done, variation, params, count)
        GLib.idle_add(self._on_morph_complete, params_list, None)

    def _on_variation_done(self, variation: Variation, params: MorphParams, count: int):
        self.variations.append(variation)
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
        noun = "Draft" if variation.preview else "Variation"
        btn.set_tooltip_text(f"{noun} {index + 1} (seed {variation.seed})")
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
            image = self._recomposite(bg_mode) or variation.image
        params = variation.params
        if params is not None:
            params = dataclasses.replace(
                params, bg_mode=bg_mode, subject_mask=None,
                output_size=self.output_size, edge_softness=self.edge_softness,
            )
        self._show_result(image, bg_mode, params)
        self.seed_spin.set_value(variation.seed)
        thumb = self.var_strip.get_first_child()
        i = 0
        while thumb is not None:
            if i == index and not thumb.get_active():
                thumb.set_active(True)
            thumb = thumb.get_next_sibling()
            i += 1
        if variation.preview and not self.is_busy:
            self.save_btn.set_sensitive(False)
            self.status_label.set_label(
                f"Showing draft {index + 1} (seed {variation.seed}). "
                "Click Morph! to render it at full quality."
            )
        elif len(self.variations) > 1 and not self.is_busy:
            self.save_btn.set_sensitive(True)
            self.status_label.set_label(
                f"Showing variation {index + 1} (seed {variation.seed}). "
                "Untick Random to reuse this seed."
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
        self.save_btn.set_sensitive(self.result_image is not None and not self._showing_preview())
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
        if params_list[0].preview:
            self.status_label.set_label(
                f"Made {done} drafts. Click one below the result, then click Morph! "
                "to render it at full quality."
            )
        elif len(params_list) > 1:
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
        if self.is_busy or self.mask_loading:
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

        # The painted mask belongs to the loaded photo, not the folder's.
        base_params = dataclasses.replace(self._collect_params(self._next_seed()), subject_mask=None)
        random_seeds = self.seed_random_check.get_active()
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
                save_png_with_metadata(out_img, os.path.join(out_dir, f"{stem}_pooltoy.png"), params)
                saved += 1
                last = (out_img, params, photo)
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
            self._show_result(last[0], last[1].bg_mode, last[1])
            self.output_canvas.set_compare_source(last[2])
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


    # ---------------------------------------------------------- preferences

    def open_preferences(self):
        if self._processing_rows is not None:
            return  # already open (e.g. Ctrl+, pressed again)
        page = Adw.PreferencesPage()

        processing = Adw.PreferencesGroup(title="Processing")
        devices = list_devices()
        device_keys = [key for key, _ in devices]
        device_row = Adw.ComboRow(title="Device", subtitle="Where morphs run")
        device_row.set_model(Gtk.StringList.new([label for _, label in devices]))
        device_row.set_selected(
            device_keys.index(self.device_choice) if self.device_choice in device_keys else 0
        )
        memory_row, memory_switch = make_switch_row(
            "Low memory mode",
            "Uses about half the memory. On a CPU, results can differ slightly; "
            "on a GPU, morphs are slower.",
            self.low_memory,
        )
        for row in (device_row, memory_row):
            processing.add(row)
        self._processing_rows = (processing, (device_row, memory_row))
        self._sync_work_state()

        def apply_processing(*_args):
            self.device_choice = device_keys[device_row.get_selected()]
            self.low_memory = memory_switch.get_active()
            if self.engine.configure(self.device_choice, self.low_memory):
                self.status_label.set_label(
                    f"Morphs will run on {self.engine.device_label()}. "
                    "Models reload on the next morph."
                )
            self._save_settings()

        device_row.connect("notify::selected", apply_processing)
        memory_switch.connect("notify::active", apply_processing)
        page.add(processing)

        output = Adw.PreferencesGroup(title="Output")
        size_row = Adw.ComboRow(
            title="Output size",
            subtitle="Generation size is sharper; the photo's size matches the original.",
        )
        size_row.set_model(Gtk.StringList.new(OUTPUT_SIZE_LABELS))
        size_row.set_selected(OUTPUT_SIZE_KEYS.index(self.output_size))
        output.add(size_row)

        edge_row = Adw.ActionRow(title="Edge softness", subtitle="Blur on the edge of the morphed toy")
        edge_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, EDGE_SOFTNESS_MAX, 0.5)
        edge_scale.set_value(self.edge_softness)
        edge_scale.set_draw_value(True)
        edge_scale.set_value_pos(Gtk.PositionType.RIGHT)
        edge_scale.set_size_request(200, -1)
        edge_scale.set_valign(Gtk.Align.CENTER)
        edge_row.add_suffix(edge_scale)
        output.add(edge_row)

        def apply_output(*_args):
            self.output_size = OUTPUT_SIZE_KEYS[size_row.get_selected()]
            self.edge_softness = edge_scale.get_value()
            self._save_settings()
            if self.is_busy or not self.engine.has_cache():
                return  # the next morph uses them
            self.status_label.set_label("Updated the result with the new output settings.")
            bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
            image = self._recomposite(bg_mode)
            if image is not None:
                params = self.result_params
                if params is not None:
                    params = dataclasses.replace(
                        params, output_size=self.output_size, edge_softness=self.edge_softness
                    )
                self._show_result(image, bg_mode, params)

        size_row.connect("notify::selected", apply_output)
        edge_scale.connect("value-changed", apply_output)
        page.add(output)

        def forget_rows(*_args):
            self._processing_rows = None
            return False

        if hasattr(Adw, "PreferencesDialog"):  # libadwaita 1.5+
            dialog = Adw.PreferencesDialog()
            dialog.add(page)
            dialog.connect("closed", forget_rows)
            dialog.present(self)
        else:
            window = Adw.PreferencesWindow(transient_for=self, modal=True)
            window.add(page)
            window.connect("close-request", forget_rows)
            window.present()


def make_switch_row(title: str, subtitle: str, active: bool) -> Tuple[Gtk.Widget, Gtk.Switch]:
    """An Adw.SwitchRow where libadwaita has one (1.4+), else a row with a switch."""
    if hasattr(Adw, "SwitchRow"):
        row = Adw.SwitchRow(title=title, subtitle=subtitle)
        row.set_active(active)
        return row, row  # SwitchRow has the same active property and signal
    row = Adw.ActionRow(title=title, subtitle=subtitle)
    switch = Gtk.Switch(valign=Gtk.Align.CENTER, active=active)
    row.add_suffix(switch)
    row.set_activatable_widget(switch)
    return row, switch


class InflatoMorphApp(Adw.Application):
    def __init__(self):
        super().__init__(application_id="io.github.gshoe2006.VinylMorph")
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        prefs_action = Gio.SimpleAction.new("preferences", None)
        prefs_action.connect("activate", self._on_preferences)
        self.add_action(prefs_action)
        self.set_accels_for_action("app.preferences", ["<Control>comma"])

    def _on_preferences(self, _action, _param):
        win = self.props.active_window
        if isinstance(win, InflatoMorphWindow):
            win.open_preferences()

    def do_activate(self):
        win = self.props.active_window
        if not win:
            win = InflatoMorphWindow(self)
        win.present()


if __name__ == "__main__":
    app = InflatoMorphApp()
    app.run(None)
