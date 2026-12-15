import dataclasses
import io
import json
import os
import random
import shutil
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango
import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from backend import (
    CUTOUT_AUTO,
    CUTOUT_CHOICES,
    DEVICE_AUTO,
    DEVICE_CPU,
    FAMILY_SD15,
    InflatoEngine,
    MorphCancelled,
    MorphParams,
    check_device,
    device_checked,
    resolve_device,
    check_sd15_checkpoint,
    inspect_lora,
    list_devices,
)
import downloads
import updater
import results_store
import webui
from core import (
    APP_ID,
    APP_WEBSITE,
    OUTPUT_SIZE_GENERATION,
    OUTPUT_SIZE_ORIGINAL,
    PNG_SETTINGS_KEY,
    QUALITY_STEPS,
    QUALITY_TURBO,
    SUBJECT_TYPE_LABELS,
    TURBO_STEPS,
    SUBJECT_TYPES,
    VALVE_STYLES,
    __version__,
    best_index,
    studio_images,
    checks_colours,
    is_person,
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

QUALITY_KEYS = [QUALITY_TURBO, "fast", "balanced", "best"]
QUALITY_LABELS = ["Turbo (8 steps)", "Fast (15 steps)", "Balanced (30 steps)", "Best (45 steps)"]

VALVE_STYLE_KEYS = list(VALVE_STYLES)
VALVE_STYLE_LABELS = [VALVE_STYLES[k][0] for k in VALVE_STYLE_KEYS]

SUBJECT_TYPE_KEYS = ["custom"] + list(SUBJECT_TYPES)
SUBJECT_TYPE_LABELS_LIST = ["Custom"] + [SUBJECT_TYPE_LABELS[k] for k in SUBJECT_TYPES]

OUTPUT_SIZE_KEYS = [OUTPUT_SIZE_ORIGINAL, OUTPUT_SIZE_GENERATION]
OUTPUT_SIZE_LABELS = ["Original photo size", "Generation size (sharper)"]
EDGE_SOFTNESS_MAX = 4.0
CUTOUT_LABELS = ["Automatic", "Best", "Fast"]  # in CUTOUT_CHOICES order
# Free memory when idle: minutes without a morph before the AI models are
# unloaded (0: never). Loading them again adds a few seconds to the next morph.
FREE_IDLE_CHOICES = [0, 5, 15, 60]
FREE_IDLE_LABELS = ["Never", "After 5 minutes", "After 15 minutes", "After an hour"]
FREE_IDLE_DEFAULT = 15
FREED_MESSAGE = "Freed the AI models' memory. The next morph loads them again (a few seconds)."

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
PHONE_BUSY_MESSAGE = "A photo from your phone is being morphed. Try again when it's done."
PHONE_QR_SIZE = 220  # pixels: a phone camera reads it from about half a metre
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
THUMB_SIZE = 72
HISTORY_MAX = 24
GIF_INFLATION_LEVELS = [0.15, 0.35, 0.55, 0.75, 0.95]
GIF_MAX_SIDE = 512

CONFIG_DIR = os.path.join(
    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "vinyl-morph"
)
SETTINGS_PATH = os.path.join(CONFIG_DIR, "settings.json")


def draw_qr(cr, width: int, height: int, text: str):
    """Draws text as a QR code: black modules on white with a 4-module quiet
    zone, whatever the theme, since phone cameras read dark-on-light codes."""
    try:
        matrix = webui.qr_matrix(text)
    except ValueError:
        return
    modules = len(matrix) + 8
    scale = max(1, min(width, height) // modules)
    side = scale * modules
    x0, y0 = (width - side) // 2, (height - side) // 2
    cr.set_source_rgb(1, 1, 1)
    cr.rectangle(x0, y0, side, side)
    cr.fill()
    cr.set_source_rgb(0, 0, 0)
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if dark:
                cr.rectangle(x0 + (x + 4) * scale, y0 + (y + 4) * scale, scale, scale)
    cr.fill()


def rgba_surface(rgba: np.ndarray) -> cairo.ImageSurface:
    """An RGBA array (height x width x 4, uint8) as a cairo surface to draw:
    cairo's ARGB32 is premultiplied B, G, R, A bytes on little-endian machines."""
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3:4].astype(np.uint16)
    bgra = np.empty((h, w, 4), np.uint8)
    bgra[..., :3] = (rgba[..., 2::-1] * alpha + 127) // 255
    bgra[..., 3] = rgba[..., 3]
    return cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, w, h, w * 4)


def pil_to_surface(pil_img: Image.Image) -> cairo.ImageSurface:
    return rgba_surface(np.asarray(pil_img.convert("RGBA")))


def pil_to_texture(pil_img: Image.Image) -> Gdk.Texture:
    """For a Gtk.Picture."""
    rgba = pil_img.convert("RGBA")
    return Gdk.MemoryTexture.new(rgba.width, rgba.height, Gdk.MemoryFormat.R8G8B8A8,
                                 GLib.Bytes.new(rgba.tobytes()), rgba.width * 4)


@dataclasses.dataclass
class Variation:
    image: Image.Image
    cache: object  # backend.CachedMorphLayers
    seed: int
    made_with: Optional[dict] = None  # settings, seed and photo path, for PNG metadata
    preview: bool = False  # a quick draft, rendered small with few steps


def mask_overlay_surface(mask: Image.Image) -> cairo.ImageSurface:
    """Tints the subject area of a mask in the canvas accent blue."""
    alpha = np.asarray(mask.convert("L"), dtype=np.uint16)
    h, w = alpha.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = MASK_TINT_RGB
    rgba[..., 3] = (alpha * MASK_TINT_ALPHA // 255).astype(np.uint8)
    return rgba_surface(rgba)


class InteractiveImageCanvas(Gtk.DrawingArea):
    """Displays the input image, lets the user click to place the PVC air valve,
    and in mask mode shows the subject mask and paints it with a brush."""

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.surface: Optional[cairo.ImageSurface] = None
        self.manual_mode: bool = False
        self.valve_xy = (0.72, 0.75)  # Normalized
        self.valve2_xy = (0.32, 0.36)  # the second valve, when one is added
        self.extra_valve: bool = False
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
        self._mask_surface: Optional[cairo.ImageSurface] = None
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

        # Keyboard painting, for mask mode: arrows move the brush, Space or
        # Enter paints, + and - change the brush size.
        self._key_brush = (0.5, 0.5)  # normalized position on the photo
        self._has_focus = False
        self.on_brush_size_key = None  # called with the new size after + or -
        keys = Gtk.EventControllerKey.new()
        keys.connect("key-pressed", self._on_key_pressed)
        self.add_controller(keys)
        focus = Gtk.EventControllerFocus.new()
        focus.connect("enter", lambda _c: self._set_focus_shown(True))
        focus.connect("leave", lambda _c: self._set_focus_shown(False))
        self.add_controller(focus)

    def set_pil_image(self, img: Image.Image):
        self.surface = pil_to_surface(img)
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
        self._mask_surface = mask_overlay_surface(mask) if mask is not None else None
        self.queue_draw()

    def set_mask_mode(self, enabled: bool):
        self.mask_mode = enabled
        self.set_cursor_from_name("crosshair" if enabled or self.manual_mode else "default")
        self.set_focusable(enabled)  # reachable with Tab while painting
        self.queue_draw()

    def _set_focus_shown(self, focused: bool):
        self._has_focus = focused
        self.queue_draw()

    def _key_brush_xy(self) -> Tuple[float, float]:
        dx, dy, dw, dh = self._img_rect
        return dx + self._key_brush[0] * dw, dy + self._key_brush[1] * dh

    def _on_key_pressed(self, _controller, keyval: int, _keycode: int, state) -> bool:
        if not self.mask_mode or self.mask is None:
            return False
        if state & (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.ALT_MASK):
            return False  # leave Ctrl/Alt combinations (Ctrl+Enter morphs) to the window
        step = 0.08 if state & Gdk.ModifierType.SHIFT_MASK else 0.02
        moves = {
            Gdk.KEY_Left: (-step, 0), Gdk.KEY_Right: (step, 0),
            Gdk.KEY_Up: (0, -step), Gdk.KEY_Down: (0, step),
            Gdk.KEY_KP_Left: (-step, 0), Gdk.KEY_KP_Right: (step, 0),
            Gdk.KEY_KP_Up: (0, -step), Gdk.KEY_KP_Down: (0, step),
        }
        if keyval in moves:
            mx, my = moves[keyval]
            x, y = self._key_brush
            self._key_brush = (min(1.0, max(0.0, x + mx)), min(1.0, max(0.0, y + my)))
            self._pointer = None  # show the keyboard brush, not the last mouse position
            self.queue_draw()
            return True
        if keyval in (Gdk.KEY_space, Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            if self.paint_locked:
                return True
            self._paint(*self._key_brush_xy())
            if self.on_mask_painted is not None:
                self.on_mask_painted()
            return True
        if keyval in (Gdk.KEY_plus, Gdk.KEY_equal, Gdk.KEY_KP_Add,
                      Gdk.KEY_minus, Gdk.KEY_KP_Subtract):
            if self.paint_locked:
                return True  # the brush controls are locked while a morph runs
            grow = keyval in (Gdk.KEY_plus, Gdk.KEY_equal, Gdk.KEY_KP_Add)
            size = self.brush_size + (0.01 if grow else -0.01)
            self.brush_size = min(BRUSH_SIZE_MAX, max(BRUSH_SIZE_MIN, round(size, 2)))
            if self.on_brush_size_key is not None:
                self.on_brush_size_key(self.brush_size)
            self.queue_draw()
            return True
        return False

    def set_extra_valve(self, enabled: bool):
        self.extra_valve = enabled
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
        self._mask_surface = mask_overlay_surface(self.mask)
        self.queue_draw()

    def _on_drag_begin(self, _gesture, x: float, y: float):
        self._drag_origin = (x, y)
        if self.mask_mode:
            self.grab_focus()  # so the keys work on the photo just clicked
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

        if not self.surface:
            cr.set_source_rgb(0.55, 0.55, 0.60)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(15)
            text = "Click 'Open Photo' or drop a human or animal portrait here"
            ext = cr.text_extents(text)
            cr.move_to((width - ext.width) / 2, (height + ext.height) / 2)
            cr.show_text(text)
            return

        pw, ph = self.surface.get_width(), self.surface.get_height()
        scale = min(width / pw, height / ph) * 0.96
        dw, dh = pw * scale, ph * scale
        dx, dy = (width - dw) / 2, (height - dh) / 2
        self._img_rect = (dx, dy, dw, dh)

        cr.save()
        cr.translate(dx, dy)
        cr.scale(scale, scale)
        cr.set_source_surface(self.surface, 0, 0)
        cr.paint()
        cr.restore()

        if self.mask_mode and self._mask_surface is not None:
            mw, mh = self._mask_surface.get_width(), self._mask_surface.get_height()
            cr.save()
            cr.translate(dx, dy)
            cr.scale(dw / mw, dh / mh)
            cr.set_source_surface(self._mask_surface, 0, 0)
            cr.paint()
            cr.restore()
            # The brush: at the mouse, or where the keys put it while focused.
            brush = self._pointer
            if brush is None and self._has_focus:
                brush = (dx + self._key_brush[0] * dw, dy + self._key_brush[1] * dh)
            if brush is not None:
                r = self.brush_size * max(dw, dh)
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
                cr.set_line_width(2.0)  # as the Compare divider
                cr.arc(brush[0], brush[1], r, 0, 6.28318)
                cr.stroke()
            return  # the valve marker would hide the mask edge being painted

        if self.manual_mode:
            markers = [self.valve_xy] + ([self.valve2_xy] if self.extra_valve else [])
            for number, (nx, ny) in enumerate(markers, start=1):
                vx = dx + nx * dw
                vy = dy + ny * dh
                cr.new_path()  # don't join this marker to the last one's label

                cr.set_source_rgba(0.20, 0.75, 1.0, 0.35)
                cr.arc(vx, vy, 18, 0, 6.28318)
                cr.fill_preserve()

                cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
                cr.set_line_width(2.2)
                cr.stroke()

                cr.arc(vx, vy, 5, 0, 6.28318)
                cr.fill()
                if self.extra_valve:  # number the markers once there are two
                    cr.set_font_size(13)
                    cr.move_to(vx + 21, vy - 12)
                    cr.text_path(str(number))
                    cr.set_source_rgba(0.0, 0.0, 0.0, 0.75)  # outlined, to read on light photos
                    cr.set_line_width(3.0)
                    cr.stroke_preserve()
                    cr.set_source_rgba(1.0, 1.0, 1.0, 0.95)
                    cr.fill()

    def _on_click(self, _gesture, _n_press, x: float, y: float):
        if self.mask_mode or not self.manual_mode or not self.surface:
            return
        dx, dy, dw, dh = self._img_rect
        if dx <= x <= dx + dw and dy <= y <= dy + dh:
            nx = (x - dx) / dw
            ny = (y - dy) / dh
            point = (max(0.05, min(0.95, nx)), max(0.05, min(0.95, ny)))
            if self.extra_valve and self._nearer_second(point, dw, dh):
                self.valve2_xy = point  # a click moves whichever marker is nearer
            else:
                self.valve_xy = point
            self.queue_draw()

    def _nearer_second(self, point: Tuple[float, float], dw: float, dh: float) -> bool:
        def dist(a):
            return ((a[0] - point[0]) * dw) ** 2 + ((a[1] - point[1]) * dh) ** 2
        return dist(self.valve2_xy) < dist(self.valve_xy)


class OutputPreviewCanvas(Gtk.DrawingArea):
    """Renders the morphed result, drawing an alpha checkerboard when transparent.

    In compare mode the original photo is drawn left of a draggable divider.
    """

    def __init__(self):
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.surface: Optional[cairo.ImageSurface] = None
        self.show_checkerboard: bool = False
        self.compare_surface: Optional[cairo.ImageSurface] = None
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
        self.surface = None
        self.queue_draw()

    def set_result(self, img: Image.Image, is_transparent: bool):
        self.surface = pil_to_surface(img)
        self.show_checkerboard = is_transparent
        self.queue_draw()

    def set_compare_source(self, img: Optional[Image.Image]):
        self.compare_surface = pil_to_surface(img) if img is not None else None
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

        if not self.surface:
            cr.set_source_rgb(0.45, 0.45, 0.50)
            cr.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            cr.set_font_size(15)
            text = "Morphed pooltoy output will appear here"
            ext = cr.text_extents(text)
            cr.move_to((width - ext.width) / 2, (height + ext.height) / 2)
            cr.show_text(text)
            return

        pw, ph = self.surface.get_width(), self.surface.get_height()
        scale = min(width / pw, height / ph) * 0.96
        dw, dh = pw * scale, ph * scale
        dx, dy = (width - dw) / 2, (height - dh) / 2
        self._img_rect = (dx, dy, dw, dh)

        if self.show_checkerboard:
            self._draw_checkerboard(cr, dx, dy, dw, dh)

        cr.save()
        cr.translate(dx, dy)
        cr.scale(scale, scale)
        cr.set_source_surface(self.surface, 0, 0)
        cr.paint()
        cr.restore()

        if self.compare_on and self.compare_surface is not None:
            split_x = dx + dw * self.divider
            cw = self.compare_surface.get_width()
            ch = self.compare_surface.get_height()
            cr.save()
            cr.rectangle(dx, dy, split_x - dx, dh)
            cr.clip()
            cr.translate(dx, dy)
            cr.scale(dw / cw, dh / ch)
            cr.set_source_surface(self.compare_surface, 0, 0)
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

        # Starts on the CPU so creating it probes no GPU; the chosen device is
        # checked in the background once the window is up (_start_device_check).
        self.engine = InflatoEngine(device=DEVICE_CPU)
        self._setup_window: Optional[ModelSetupWindow] = None
        self._setup_offered = False  # the setup window opens by itself once per run
        self.source_image: Optional[Image.Image] = None
        self.result_image: Optional[Image.Image] = None
        self.lora_path: Optional[str] = None
        self.lora_family: Optional[str] = None
        self.sd15_base_path: Optional[str] = None  # None = default Stable Diffusion 1.5
        self.lora_tag_choices: Dict[str, List[str]] = {}  # per LoRA file
        self.lora_trigger_words: Dict[str, str] = {}  # typed trigger words, per LoRA file
        self.source_path: Optional[str] = None
        self.variations: List[Variation] = []
        self.selected_variation = -1
        self.history: List[Tuple[Variation, Optional[Image.Image]]] = []  # (result, its photo)
        # History is kept on disk too, so it's still there after a restart
        self.history_store = results_store.ResultStore(
            os.path.join(results_store.data_dir(), "history"), HISTORY_MAX)
        self._result_source: Optional[Image.Image] = None
        self._shown_made_with: Optional[dict] = None  # how the result on screen was made
        self._cancellable = False
        self.presets: Dict[str, dict] = {}
        self.is_busy = False
        self.cancel_event: Optional[threading.Event] = None
        # Held while the window or a phone (webui) uses the engine: one at a time.
        self.engine_lock = threading.Lock()
        self._holding_engine = False
        self.phone_server: Optional[webui.PhoneServer] = None
        self.phone_morphing = False  # a photo from a phone is being morphed
        self._phone_rows = None  # rows of an open Phone Access dialog
        self._phone_away_row = None  # its Tailscale address, when this computer has one
        self._phone_problem: Optional[str] = None  # why phone access couldn't start

        # Mask for the loaded photo: rembg's, and whether the user painted it.
        self.auto_mask: Optional[Image.Image] = None
        self.mask_edited = False  # only a painted mask replaces rembg in the morph
        self.mask_loading = False
        self.device_probing = False  # a GPU check is running in the background
        self._photo_token = 0  # bumped per photo, so a late mask isn't applied to the next one
        self._processing_rows = None  # (group, rows) of an open Preferences dialog

        # Preferences (the Settings page).
        self.device_choice = DEVICE_AUTO
        self.low_memory = False
        self.cutout = CUTOUT_AUTO       # photo cut-out: automatic, best or fast
        self.free_idle_minutes = FREE_IDLE_DEFAULT  # unload the models after this long idle (0: never)
        self._idle_timer = None         # GLib source of the pending idle unload
        self.phone_https = False        # Phone Access over HTTPS, with a self-signed certificate
        self.output_size = OUTPUT_SIZE_ORIGINAL
        self.edge_softness = 1.0
        self.check_updates = True       # once a day, ask GitHub whether a newer version is out
        self.last_update_check = 0.0    # time.time() of the last successful check
        self.available_release: Optional[updater.Release] = None
        self._checking_update = False
        self._downloading_update = False
        self._applying_subject_type = False
        self._restoring_settings = False  # settings being applied: valve toggles stay quiet
        self._filling_trigger = False  # the trigger field is being filled for a LoRA

        self._build_ui()
        self._install_actions()
        self._load_settings()
        self.connect("close-request", self._on_close_request)
        self._start_device_check()
        GLib.timeout_add_seconds(3, self._maybe_check_for_updates)

    # ------------------------------------------------------------- device

    @property
    def _working(self) -> bool:
        """A morph (here or from a phone), a mask load or a GPU check is running."""
        return (self.is_busy or self.mask_loading or self.device_probing or self.phone_morphing
                or self._phone_has_engine)

    @property
    def _phone_has_engine(self) -> bool:
        """A phone's morph holds the engine (and its cached result) right now."""
        return self.engine_lock.locked() and not self._holding_engine

    def _say_busy(self):
        self.status_label.set_label(
            PHONE_BUSY_MESSAGE if self._phone_has_engine or (self.phone_morphing and not self.is_busy)
            else BUSY_MESSAGE)

    def _start_device_check(self):
        """Checks the saved device in the background: the first use of a GPU can
        take a few seconds, which would freeze the window on the main thread."""
        self.device_probing = True
        self._sync_work_state()
        if self.status_label.get_label().startswith("Backend ready"):
            self.status_label.set_label("Checking the graphics card...")
        choice = self.device_choice

        def work():
            problem = check_device(choice)
            # Check every GPU now, so later choices in Preferences (Automatic
            # included) and configure() read cached answers on the main thread.
            for key, _label in list_devices():
                check_device(key)
            resolve_device(DEVICE_AUTO)
            GLib.idle_add(self._on_device_checked, choice, problem)

        threading.Thread(target=work, daemon=True).start()

    def _on_device_checked(self, choice: str, problem: Optional[str]):
        saved_label = dict(list_devices()).get(choice, choice)
        if problem:  # a saved GPU this PyTorch build can't run on
            self.device_choice = DEVICE_AUTO
        self.engine.configure(self.device_choice, self.low_memory)
        self.device_probing = False
        self._sync_work_state()
        label = self.status_label.get_label()
        if problem:
            message = (
                f"{saved_label} can't run morphs with this PyTorch build, so morphs will run on "
                f"{self.engine.device_label()} (Automatic)."
            )
            # Keep the "Restored your last settings…" message, if there is one.
            self.status_label.set_label(
                f"{label} {message}" if label.startswith("Restored") else message
            )
        elif label.startswith(("Backend ready", "Checking the graphics card")) or label in (BUSY_MESSAGE, PHONE_BUSY_MESSAGE):
            # BUSY_MESSAGE: something was tried during the check; it's done now.
            self.status_label.set_label(self._ready_message())
        if not self._setup_offered:  # the device decides which model files are needed
            self._setup_offered = True
            self.open_model_setup(only_if_missing=True)
        return False

    def open_model_setup(self, only_if_missing: bool = False):
        """The first-time setup window, which downloads the AI models with a
        progress bar. only_if_missing: open only if some aren't downloaded yet."""
        if self._setup_window is not None and self._setup_window.state not in ("closed", "done"):
            self._setup_window.in_background = False
            self._setup_window.present()
            return
        try:
            missing = self.engine.missing_downloads()
        except Exception as exc:  # an engine without it, or a library that can't tell
            print(f"couldn't check the model downloads ({exc})")
            return
        if only_if_missing and not missing:
            return
        self._setup_window = ModelSetupWindow(self, missing)
        self._setup_window.present()

    def show_setup_progress(self, text: str):
        """The setup window's progress while it's hidden, in the status line
        (unless a morph is using it)."""
        if not self._working:
            self.status_label.set_label(text)

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        toolbar_view = Adw.ToolbarView()
        self.set_content(toolbar_view)

        header = Adw.HeaderBar()
        toolbar_view.add_top_bar(header)

        # Shown when a newer release is out.
        self.update_banner = Adw.Banner(button_label="Update…")
        self.update_banner.connect("button-clicked", lambda _b: self.open_update_dialog())
        toolbar_view.add_top_bar(self.update_banner)

        # Shown with a History result from an earlier session, whose layers
        # weren't kept: Morph Again makes it again, with its photo and seed.
        self.earlier_banner = Adw.Banner(
            title="From an earlier session: to change its background or make it 3D, morph it again.",
            button_label="Morph Again")
        self.earlier_banner.connect("button-clicked", lambda _b: self.morph_again())
        toolbar_view.add_top_bar(self.earlier_banner)
        self._earlier_entry = None  # (variation, photo) the banner is about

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

        menu = Gio.Menu()
        menu.append("Phone Access", "win.phone-access")
        menu.append("Download AI Models…", "win.model-setup")
        menu.append("Free Memory", "win.free-memory")
        menu.append("Preferences", "win.preferences")
        menu.append("Check for Updates", "win.check-updates")
        menu.append("About Vinyl-Morph", "win.about")
        menu_btn = Gtk.MenuButton()
        menu_btn.set_icon_name("open-menu-symbolic")
        menu_btn.set_tooltip_text("Main menu")
        menu_btn.set_menu_model(menu)
        header.pack_end(menu_btn)  # outermost: packed before the other end buttons

        export_menu = Gio.Menu()
        export_menu.append("Export Before/After…", "win.export-before-after")
        export_menu.append("Make Inflation GIF…", "win.export-gif")
        export_menu.append("3D Model…", "win.export-3d")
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
        # Both title rows share a height, so the panels line up even if their
        # toggle buttons (Edit Mask, Compare) differ in height.
        title_rows = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.VERTICAL)
        orig_title = Gtk.CenterBox()
        lbl_orig = Gtk.Label(label="Original Photo")
        lbl_orig.add_css_class("title-4")
        orig_title.set_center_widget(lbl_orig)
        self.mask_btn = Gtk.ToggleButton(label="Edit Mask")
        self.mask_btn.set_tooltip_text(
            "Show the mask of what gets morphed and paint parts in or out of it. "
            "On the photo, arrow keys move the brush (Shift for bigger steps), Space or Enter "
            "paints, and + or - resize it."
        )
        self.mask_btn.set_sensitive(False)
        self.mask_btn.connect("toggled", self._on_mask_toggled)
        orig_title.set_end_widget(self.mask_btn)
        title_rows.add_widget(orig_title)
        left_col.append(orig_title)

        left_frame = Gtk.Frame()
        self.input_canvas = InteractiveImageCanvas()
        self.input_canvas.on_mask_painted = self._on_mask_painted
        self.input_canvas.on_brush_size_key = lambda size: self.brush_scale.set_value(size)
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
        threading.Thread(target=self._load_saved_history, name="history", daemon=True).start()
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
        self.shape_guide_scale = self._make_slider(sliders_row, "Shape Guide", 0.5)
        self.shape_guide_scale.set_tooltip_text(
            "How closely the toy follows the photo's outlines, face and hair. "
            "Lower is more toy-like; higher keeps more likeness."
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

        # Valve design and placement share one popover so the row stays narrow.
        valve_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        valve_box.set_valign(Gtk.Align.CENTER)
        valve_lbl = Gtk.Label(label="Valve:")
        self.valve_btn = Gtk.MenuButton(label=VALVE_STYLE_LABELS[0])
        valve_box.set_tooltip_text("The air valve's design, a second valve, and placing them by hand")
        valve_popover = Gtk.Popover()
        valve_rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        valve_rows.set_margin_top(10)
        valve_rows.set_margin_bottom(10)
        valve_rows.set_margin_start(10)
        valve_rows.set_margin_end(10)
        valve_popover.set_child(valve_rows)
        self.valve_btn.set_popover(valve_popover)
        valve_box.append(valve_lbl)
        valve_box.append(self.valve_btn)
        opts_row.append(valve_box)

        def valve_row(title: str, widget: Gtk.Widget, tooltip: str) -> Gtk.Box:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            lbl = Gtk.Label(label=title)
            lbl.set_xalign(0.0)
            lbl.set_hexpand(True)
            row.set_tooltip_text(tooltip)
            row.append(lbl)
            row.append(widget)
            valve_rows.append(row)
            return row

        self.valve_style_dropdown = Gtk.DropDown.new_from_strings(VALVE_STYLE_LABELS)
        self.valve_style_dropdown.set_selected(0)
        self.valve_style_dropdown.connect("notify::selected", self._on_valve_style_changed)
        valve_row("Design:", self.valve_style_dropdown, "The air valve's design")

        self.extra_valve_switch = Gtk.Switch()
        self.extra_valve_switch.set_valign(Gtk.Align.CENTER)
        self.extra_valve_switch.connect("notify::active", self._on_extra_valve_toggled)
        self.extra_valve_box = valve_row(
            "Second Valve:", self.extra_valve_switch,
            "Add a second valve. It's placed automatically, or by hand with Manual Valve on.",
        )

        self.valve_switch = Gtk.Switch()
        self.valve_switch.set_valign(Gtk.Align.CENTER)
        self.valve_switch.connect("notify::active", self._on_valve_mode_toggled)
        self.manual_valve_box = valve_row(
            "Manual Valve:", self.valve_switch,
            "Off: valves are placed automatically. On: click the photo to place them.",
        )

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
        self.quality_dropdown.set_tooltip_text(
            "Fewer steps finish sooner; more steps add detail. Turbo is about 3x faster "
            "than Balanced"
        )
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

        subject_type_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        subject_type_box.set_valign(Gtk.Align.CENTER)
        subject_type_lbl = Gtk.Label(label="Subject Type:")
        self.subject_type_dropdown = Gtk.DropDown.new_from_strings(SUBJECT_TYPE_LABELS_LIST)
        self.subject_type_dropdown.set_selected(0)
        self.subject_type_dropdown.set_tooltip_text(
            "Set Puffiness and Vinyl Strength for a kind of subject"
        )
        self.subject_type_dropdown.connect("notify::selected", self._on_subject_type_changed)
        subject_type_box.append(subject_type_lbl)
        subject_type_box.append(self.subject_type_dropdown)
        gen_row.append(subject_type_box)

        var_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        var_box.set_valign(Gtk.Align.CENTER)
        var_lbl = Gtk.Label(label="Variations:")
        self.var_dropdown = Gtk.DropDown.new_from_strings([str(n) for n in VARIATION_COUNTS])
        self.var_dropdown.set_selected(0)
        self.var_dropdown.set_tooltip_text(
            "Make several results with different seeds, then pick one. In Batch Folder, "
            "the most toy-like of them is saved for each photo."
        )
        var_box.append(var_lbl)
        var_box.append(self.var_dropdown)
        gen_row.append(var_box)

        self.tags_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        trigger_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        trigger_box.set_valign(Gtk.Align.START)
        trigger_lbl = Gtk.Label(label="Trigger Words:")
        self.lora_trigger_entry = Gtk.Entry()
        self.lora_trigger_entry.set_placeholder_text("e.g. pooltoy, inflatable")
        self.lora_trigger_entry.set_width_chars(20)
        self.lora_trigger_entry.set_tooltip_text(
            "Words this LoRA was trained with, if it doesn't list them itself (see its "
            "download page). They are always added to the prompt."
        )
        self.lora_trigger_entry.connect("changed", self._on_lora_trigger_changed)
        trigger_box.append(trigger_lbl)
        trigger_box.append(self.lora_trigger_entry)
        self.tags_row.append(trigger_box)
        tags_lbl = Gtk.Label(label="LoRA Tags:")
        self.tags_lbl = tags_lbl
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
        self.tags_row.set_visible(False)  # shown while a LoRA is loaded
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
            "subject_type": SUBJECT_TYPE_KEYS[self.subject_type_dropdown.get_selected()],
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
            "lora_trigger_words": self.lora_trigger_words,
            "lora_trigger": self.lora_trigger_words.get(self.lora_path, "") if self.lora_path else "",
            "upscale": self.upscale_switch.get_active(),
            "detail_pass": self.detail_switch.get_active(),
            "shape_guide": self.shape_guide_scale.get_value(),
            "valve_style": VALVE_STYLE_KEYS[self.valve_style_dropdown.get_selected()],
            "extra_valve": self.extra_valve_switch.get_active(),
        }

    def _save_settings(self):
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            tmp_path = SETTINGS_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(dict(self._settings_dict(), presets=self.presets,
                               preferences=self._preferences_dict()), f, indent=2)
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
        prefs = s.get("preferences")
        if isinstance(prefs, dict):
            self._apply_preferences(prefs)
        if self._apply_settings(s):
            self.status_label.set_label(
                f"Restored your last settings, including LoRA {os.path.basename(self.lora_path)}. "
                "Load a photo to begin."
            )

    def _apply_settings(self, s: dict) -> bool:
        """Applies a settings dict (saved settings, a preset or a PNG's metadata).
        Returns True when it switched to a LoRA."""
        self._restoring_settings = True
        try:
            return self._apply_settings_quietly(s)
        finally:
            self._restoring_settings = False

    def _apply_settings_quietly(self, s: dict) -> bool:
        def restore(key, apply):
            if key in s:
                try:
                    apply(s[key])
                except (TypeError, ValueError, KeyError, IndexError):
                    pass

        restore("gloss", lambda v: self.gloss_scale.set_value(float(v)))
        restore("inflation", lambda v: self.inflation_scale.set_value(float(v)))
        restore("vinyl_strength", lambda v: self.vinyl_strength_scale.set_value(float(v)))
        # After the sliders: moving them sets the subject type to Custom.
        if "subject_type" in s:
            restore("subject_type", lambda v: self._set_subject_type_silently(SUBJECT_TYPE_KEYS.index(v)))
        else:
            self._set_subject_type_silently(0)  # older settings: the sliders are custom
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
        restore("lora_trigger_words", lambda v: self.lora_trigger_words.update(
            {str(k): str(words) for k, words in dict(v).items()}
        ))
        if isinstance(s.get("lora_trigger"), str) and isinstance(s.get("lora_path"), str):
            # A preset or result PNG: the words it was made with, for its LoRA.
            self.lora_trigger_words[s["lora_path"]] = s["lora_trigger"]
        restore("upscale", lambda v: self.upscale_switch.set_active(bool(v)))
        restore("detail_pass", lambda v: self.detail_switch.set_active(bool(v)))
        restore("shape_guide", lambda v: self.shape_guide_scale.set_value(float(v)))
        restore("valve_style", lambda v: self.valve_style_dropdown.set_selected(VALVE_STYLE_KEYS.index(v)))
        restore("extra_valve", lambda v: self.extra_valve_switch.set_active(bool(v)))

        base = s.get("sd15_base_path")
        if isinstance(base, str) and os.path.isfile(base) and not check_sd15_checkpoint(base):
            self._apply_sd15_base(base, announce=False)
        lora = s.get("lora_path")
        if isinstance(lora, str) and os.path.isfile(lora):
            return self._apply_lora(lora, announce=False)
        if "lora_path" in s and lora is None and self.lora_path is not None:
            self._on_lora_clear_clicked(None)  # the settings were made without a LoRA
        return False

    def _preferences_dict(self) -> dict:
        return {
            "device": self.device_choice,
            "low_memory": self.low_memory,
            "cutout": self.cutout,
            "free_idle_minutes": self.free_idle_minutes,
            "phone_https": self.phone_https,
            "output_size": self.output_size,
            "edge_softness": self.edge_softness,
            "check_updates": self.check_updates,
            "last_update_check": self.last_update_check,
            # So the banner comes back after a restart until the update is installed.
            "update_release": updater.release_to_json(self.available_release)
            if self.available_release else None,
        }

    def _apply_preferences(self, prefs: dict):
        known_devices = {key for key, _ in list_devices()}
        device = prefs.get("device")
        # A GPU saved on another machine falls back to Automatic.
        self.device_choice = device if device in known_devices else DEVICE_AUTO
        self.low_memory = bool(prefs.get("low_memory", False))
        self.cutout = prefs.get("cutout") if prefs.get("cutout") in CUTOUT_CHOICES else CUTOUT_AUTO
        self.engine.cutout = self.cutout
        idle = prefs.get("free_idle_minutes", FREE_IDLE_DEFAULT)
        self.free_idle_minutes = idle if idle in FREE_IDLE_CHOICES else FREE_IDLE_DEFAULT
        self.phone_https = bool(prefs.get("phone_https", False))
        if prefs.get("output_size") in OUTPUT_SIZE_KEYS:
            self.output_size = prefs["output_size"]
        try:
            self.edge_softness = max(0.0, min(EDGE_SOFTNESS_MAX, float(prefs.get("edge_softness", 1.0))))
        except (TypeError, ValueError):
            pass
        self.check_updates = bool(prefs.get("check_updates", True))
        try:
            last = float(prefs.get("last_update_check", 0.0))
        except (TypeError, ValueError):
            last = 0.0
        # A time in the future (the clock changed) or not a number counts as never.
        self.last_update_check = last if 0.0 <= last <= time.time() else 0.0
        saved = prefs.get("update_release")
        if saved:
            try:
                release = updater.release_from_json(saved)
            except updater.UpdateError:
                release = None
            if release and updater.is_newer(release.version, __version__):
                self._show_update(release)

    def _on_close_request(self, _window) -> bool:
        if self.cancel_event is not None:
            self.cancel_event.set()
        self._stop_phone_access()
        self._save_settings()
        return False  # let the window close

    # ------------------------------------------------------------ controls

    def _on_vinyl_style_changed(self, dropdown: Gtk.DropDown, _pspec):
        style_key = VINYL_STYLE_KEYS[dropdown.get_selected()]
        self.tint_btn.set_sensitive(style_key in TINTABLE_STYLES)

    def _on_bg_mode_changed(self, dropdown: Gtk.DropDown, _pspec):
        if self.is_busy or self._phone_has_engine or not self.engine.has_cache():
            return
        bg_mode = BG_MODE_KEYS[dropdown.get_selected()]
        recomposited = self._recomposite(bg_mode)
        if recomposited is not None:
            self.result_image = recomposited
            self.output_canvas.set_result(
                recomposited, is_transparent=(bg_mode == "transparent")
            )
            self.status_label.set_label(
                f"Switched background to '{BG_MODE_LABELS[dropdown.get_selected()]}' (cached)."
            )

    def _valve_placement_message(self) -> str:
        two = self.extra_valve_switch.get_active()
        if self.valve_switch.get_active():
            return ("Click the photo to place the valves: each click moves the nearer one."
                    if two else "Click the photo where the air valve should go.")
        return ("The air valves will be placed automatically." if two
                else "The air valve will be placed automatically.")

    def _on_valve_mode_toggled(self, switch: Gtk.Switch, _pspec):
        self.input_canvas.set_manual_mode(switch.get_active())
        if not self._restoring_settings:
            self.status_label.set_label(self._valve_placement_message())

    def _on_extra_valve_toggled(self, switch: Gtk.Switch, _pspec):
        self.input_canvas.set_extra_valve(switch.get_active())
        if not self._restoring_settings:  # keep the startup or "restored" message
            self.status_label.set_label(self._valve_placement_message())

    def _on_valve_style_changed(self, dropdown: Gtk.DropDown, _pspec):
        self.valve_btn.set_label(VALVE_STYLE_LABELS[dropdown.get_selected()])
        # No valve leaves nothing to place or add.
        has_valve = VALVE_STYLE_KEYS[dropdown.get_selected()] != "none"
        self.extra_valve_box.set_sensitive(has_valve)
        self.manual_valve_box.set_sensitive(has_valve)
        self.input_canvas.set_manual_mode(has_valve and self.valve_switch.get_active())

    def _on_seed_random_toggled(self, check: Gtk.CheckButton):
        self.seed_spin.set_sensitive(not check.get_active())

    def _on_compare_toggled(self, btn: Gtk.ToggleButton):
        self.output_canvas.set_compare(btn.get_active())

    def _ready_message(self) -> str:
        return f"Backend ready ({self.engine.device_label()}). Load a photo to begin."

    # ------------------------------------------------------ subject type

    def _set_subject_type_silently(self, index: int):
        self._applying_subject_type = True
        try:
            self.subject_type_dropdown.set_selected(index)
        finally:
            self._applying_subject_type = False

    def _on_subject_type_changed(self, dropdown: Gtk.DropDown, _pspec):
        if self._applying_subject_type:
            return
        key = SUBJECT_TYPE_KEYS[dropdown.get_selected()]
        if key == "custom":
            return
        puffiness, vinyl_strength = SUBJECT_TYPES[key]
        self._applying_subject_type = True
        try:
            self.inflation_scale.set_value(puffiness)
            self.vinyl_strength_scale.set_value(vinyl_strength)
        finally:
            self._applying_subject_type = False

    def _on_shape_slider_changed(self, _scale: Gtk.Scale):
        # Moving Puffiness or Vinyl Strength by hand leaves the subject type.
        if not self._applying_subject_type and self.subject_type_dropdown.get_selected() != 0:
            self._set_subject_type_silently(0)

    # --------------------------------------------------------------- mask

    def _on_mask_toggled(self, btn: Gtk.ToggleButton):
        active = btn.get_active()
        self.brush_strip.set_visible(active)
        self.input_canvas.set_mask_mode(active)
        if not active or self.input_canvas.mask is not None or self.source_image is None:
            if active:
                self.status_label.set_label(
                    "Drag on the photo to paint the mask, or press Tab and use the arrow keys and Space. "
                    "Blue is what gets morphed."
                )
            elif self.mask_edited:
                self.status_label.set_label(
                    "Morphs of this photo keep using your edited mask. "
                    "Reset it under Edit Mask to go back to the automatic one."
                )
            return
        if self._working:
            btn.set_active(False)
            self._say_busy()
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
            "Drag on the photo to paint the mask, or press Tab and use the arrow keys and Space. "
            "Blue is what gets morphed."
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

    # ------------------------------------------------------- shortcuts

    def _install_actions(self):
        """Window actions; their keyboard shortcuts are set in InflatoMorphApp."""
        def add(name, callback):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", lambda _a, _p: callback())
            self.add_action(action)

        add("open", lambda: self._on_open_clicked(None))
        add("model-setup", self.open_model_setup)
        add("free-memory", self.free_memory)
        add("export", self._on_export_shortcut)
        add("export-before-after", self._on_export_before_after)
        add("export-gif", self._on_export_gif)
        add("export-3d", self._on_export_3d)
        add("morph", self._on_morph_shortcut)
        add("cancel", lambda: self._cancel_morph() if self.is_busy and self._cancellable else None)
        add("paste", self._on_paste_shortcut)
        add("phone-access", self.open_phone_access)
        add("preferences", self.open_preferences)
        add("about", self.open_about)
        add("check-updates", lambda: self.check_for_updates(manual=True))

    def _on_morph_shortcut(self):
        if self._working:
            self._say_busy()
        elif self.source_image is not None:
            self._on_morph_clicked(None)

    def _on_export_shortcut(self):
        if self._working:
            self._say_busy()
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
        settings.pop("lora_trigger_words", None)
        settings["lora_tags"] = self.lora_tag_choices.get(self.lora_path) if self.lora_path else None
        self.presets[name] = settings
        self.preset_name_entry.set_text("")
        self._rebuild_presets_list()
        self._save_settings()
        self.status_label.set_label(f"{'Updated' if replaced else 'Saved'} preset '{name}'.")

    def _on_preset_apply(self, _btn, name: str):
        self.presets_popover.popdown()
        if self.is_busy:
            self._say_busy()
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
        if self._working:
            self._say_busy()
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

    def _hide_earlier_banner(self):
        self._earlier_entry = None
        self.earlier_banner.set_revealed(False)

    def morph_again(self):
        """Makes a History result from an earlier session again: its photo (the
        original file if it's still there, else the copy kept with History),
        the settings it was made with and its seed, then morphs."""
        entry = self._earlier_entry
        if entry is None:
            return
        if self._working:
            self._say_busy()
            return
        variation, kept_photo = entry
        settings = variation.made_with or {}
        path = settings.get("source_path")
        if isinstance(path, str) and os.path.isfile(path):
            try:
                with Image.open(path) as opened:
                    photo = opened.convert("RGB")
                label = os.path.basename(path)
            except (OSError, ValueError):
                path, photo = None, None
        else:
            path, photo = None, None
        if photo is None:
            if kept_photo is None:
                self.status_label.set_label("This result's photo wasn't kept. Open the photo to morph it again.")
                return
            photo, label = kept_photo.copy(), "the photo kept with History"
        self._hide_earlier_banner()
        self.source_path = path
        self._set_source_image(photo, label)
        if settings:
            self._apply_settings(settings)
        self.seed_random_check.set_active(False)  # the same seed makes the same toy
        self.seed_spin.set_value(variation.seed)
        self.status_label.set_label(f"Morphing it again with seed {variation.seed}...")
        self._on_morph_clicked(self.morph_btn)

    def _set_source_image(self, image: Image.Image, label: str) -> bool:
        self._hide_earlier_banner()
        self.source_image = image
        self._photo_token += 1
        self.auto_mask = None
        self.mask_edited = False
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
        self.input_canvas.set_pil_image(self.source_image)  # also clears the mask
        self.mask_btn.set_active(False)
        self.mask_btn.set_sensitive(True)
        self.morph_btn.set_sensitive(True)
        self.preview_btn.set_sensitive(True)
        self.status_label.set_label(f"Loaded: {label}")
        return True

    def _paste_photo(self):
        if self._working:
            self._say_busy()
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
            self._say_busy()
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
            self._say_busy()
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

    def _on_lora_trigger_changed(self, entry: Gtk.Entry):
        if self.lora_path is not None and not self._filling_trigger:
            self.lora_trigger_words[self.lora_path] = entry.get_text()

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
        has_tags = bool(info.trigger or info.available)
        self.tags_lbl.set_visible(has_tags)
        self.tags_flow.set_visible(has_tags)
        self._filling_trigger = True
        try:
            self.lora_trigger_entry.set_text(self.lora_trigger_words.get(self.lora_path, ""))
        finally:
            self._filling_trigger = False
        self.tags_row.set_visible(True)  # the trigger words field, at least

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
            self._say_busy()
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
            self._say_busy()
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

    def _can_export(self, needs_result: bool = True) -> bool:
        """True if nothing is running and (when needed) a full-quality result is shown;
        else says why not."""
        if self._working:
            self._say_busy()
            return False
        if needs_result and not self.result_image:
            self.status_label.set_label("Morph a photo first.")
            return False
        if needs_result and self._showing_preview():
            self.status_label.set_label("Click Morph! to render this draft at full quality first.")
            return False
        return True

    def _ask_save_path(self, title: str, name: str, on_path, needs_result: bool = True):
        if not self._can_export(needs_result):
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
        if not self._enter_busy(cancellable=False, label="Exporting..."):
            return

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
        if not self._enter_busy():
            return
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

    def _on_export_3d(self):
        """Builds a 3D model of the result (the first time, a few seconds) and
        opens the 3D Model window."""
        if not self._can_export():
            return
        if not self._enter_busy(cancellable=False, label="Building 3D..."):
            return

        def work():
            try:
                mesh = self.engine.toy_model(
                    status_cb=lambda m: GLib.idle_add(self.status_label.set_label, m))
                GLib.idle_add(self._show_model, mesh, None)
            except Exception as exc:
                GLib.idle_add(self._show_model, None, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _show_model(self, mesh, err: Optional[str]):
        self._leave_busy()
        if mesh is None:
            self.status_label.set_label(f"Couldn't build the 3D model: {err or 'no result'}")
            return False
        import viewer3d

        self.status_label.set_label("3D model ready: turn it with the sliders, then save.")
        viewer3d.ModelViewer(self, mesh, self.status_label.set_label).present()
        return False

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
            valve2_xy=self.input_canvas.valve2_xy,
            extra_valve=self.extra_valve_switch.get_active(),
            valve_style=VALVE_STYLE_KEYS[self.valve_style_dropdown.get_selected()],
            shape_guide=self.shape_guide_scale.get_value(),
            lora_path=self.lora_path,
            lora_scale=self.lora_scale.get_value(),
            sd15_base=self.sd15_base_path,
            lora_tags=self.lora_tag_choices.get(self.lora_path) if self.lora_path else None,
            lora_trigger=self.lora_trigger_words.get(self.lora_path, "") if self.lora_path else "",
            bg_mode=BG_MODE_KEYS[self.bg_dropdown.get_selected()],
            vinyl_style=VINYL_STYLE_KEYS[self.vinyl_dropdown.get_selected()],
            tint_rgb=self._get_selected_tint_rgb(),
            seed=seed,
            steps=TURBO_STEPS if quality == QUALITY_TURBO else QUALITY_STEPS[quality],
            turbo=quality == QUALITY_TURBO,
            subject_type=SUBJECT_TYPE_KEYS[self.subject_type_dropdown.get_selected()],
            subject=self.subject_entry.get_text().strip(),
            detail_pass=self.detail_switch.get_active(),
        )

    def _next_seed(self) -> int:
        if self.seed_random_check.get_active():
            self.seed_spin.set_value(random.randint(0, SEED_MAX))
        else:
            self.seed_spin.update()  # commit a value typed without pressing Enter
        return int(self.seed_spin.get_value())

    def _enter_busy(self, cancellable: bool = True, label: str = "Cancel") -> bool:
        """Locks the controls for a job on the engine. False (and nothing
        locked) if a phone's morph took the engine first."""
        if not self.engine_lock.acquire(blocking=False):
            self.status_label.set_label(PHONE_BUSY_MESSAGE)
            return False
        self._holding_engine = True
        self._stop_idle_timer()
        self.is_busy = True
        self._cancellable = cancellable
        self.cancel_event = threading.Event()
        self.morph_btn.set_label(label)
        self.morph_btn.remove_css_class("suggested-action")
        if cancellable:
            self.morph_btn.add_css_class("destructive-action")
        self.morph_btn.set_sensitive(cancellable)
        self.save_btn.set_sensitive(False)
        self.preview_btn.set_sensitive(False)
        self.mask_btn.set_sensitive(False)
        self.progress.set_fraction(0.0)
        self._sync_work_state()
        return True

    def _leave_busy(self):
        if self._holding_engine:
            self._holding_engine = False
            self.engine_lock.release()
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
        self._start_idle_timer()

    def _start_idle_timer(self):
        """(Re)starts the countdown to unloading the models while idle."""
        self._stop_idle_timer()
        if self.free_idle_minutes > 0:
            self._idle_timer = GLib.timeout_add_seconds(self.free_idle_minutes * 60, self._on_idle)

    def _stop_idle_timer(self):
        if self._idle_timer is not None:
            GLib.source_remove(self._idle_timer)
            self._idle_timer = None

    def _on_idle(self) -> bool:
        self._idle_timer = None
        self.free_memory(automatic=True)
        return False

    def free_memory(self, automatic: bool = False):
        """Unloads the AI models (menu: Free Memory; or after a while idle).
        Not while the window or a phone is using the engine."""
        if self.is_busy or self.phone_morphing or not self.engine_lock.acquire(blocking=False):
            if automatic:
                self._start_idle_timer()  # try again later
            else:
                self.status_label.set_label("The AI models are in use. Try again when the morph is done.")
            return

        def work():
            try:
                freed = self.engine.free_memory()
            except Exception as exc:  # an engine without it: nothing to free
                print(f"couldn't free the models' memory ({exc})")
                freed = False
            finally:
                self.engine_lock.release()
            GLib.idle_add(done, freed)

        def done(freed):
            if not self.is_busy and (freed or not automatic):
                self.status_label.set_label(FREED_MESSAGE if freed else "The AI models aren't loaded.")
            return False

        threading.Thread(target=work, daemon=True).start()

    def _sync_work_state(self):
        """Locks what can't change while a morph or mask is being worked on: the
        brush, and the Processing rows of an open Preferences dialog."""
        working = self._working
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

    @property
    def output_canvas_source(self) -> Optional[Image.Image]:
        return self._result_source if self._result_source is not None else self.source_image

    def _show_result(self, img: Image.Image, bg_mode: str, source: Optional[Image.Image] = None):
        self._result_source = source
        self.result_image = img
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
        if self._working:
            self._say_busy()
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
        if self._working:
            self._say_busy()
            return
        if not self.source_image:
            return
        first_seed = self._next_seed()
        params_list = [
            self._collect_params((first_seed + i) % (SEED_MAX + 1), preview=True)
            for i in range(PREVIEW_COUNT)
        ]
        self._start_morph(params_list)

    def _show_progress(self, msg: str, cancel_event: threading.Event) -> None:
        """From a worker thread: shows msg on the status line and, while models
        download for the first time, how far they've got on the progress bar."""
        if cancel_event.is_set():
            return
        GLib.idle_add(self.status_label.set_label, msg)
        fraction = getattr(self.engine, "download_fraction", None)
        if fraction is not None:
            GLib.idle_add(self.progress.set_fraction, fraction)

    def _start_morph(self, params_list: List[MorphParams]):
        if not self._enter_busy():
            return
        self._run_made_with = self._made_with(params_list[0].seed, self.source_path)
        self._clear_variations()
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
        images, caches = [], []
        for idx, params in enumerate(params_list):
            noun = "Draft" if params.preview else "Variation"
            prefix = f"{noun} {idx + 1}/{count}: " if count > 1 else ""

            def update_status(msg: str, prefix=prefix):
                self._show_progress(prefix + msg, cancel_event)

            def update_step(step: int, total: int, idx=idx, prefix=prefix):
                if cancel_event.is_set():
                    return
                if count > 1:  # the models are in place: fetch the picking model meanwhile
                    self.engine.prefetch_scorer()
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
            images.append(out_img)
            caches.append(cache)
            variation = Variation(out_img, cache, params.seed, preview=params.preview)
            GLib.idle_add(self._on_variation_done, variation, params, count)
        scores = None
        if count > 1 and not cancel_event.is_set():
            GLib.idle_add(self.status_label.set_label, "Picking the most toy-like result...")
            try:
                scores = self.engine.toy_scores(
                    images, source=src_img, keep_hair=is_person(params_list[0]),
                    check_colours=checks_colours(params_list[0]),
                    subject_mask=params_list[0].subject_mask,
                    studio=studio_images(caches),
                    status_cb=lambda msg: self._show_progress(msg, cancel_event),
                    cancel_event=cancel_event,
                )
            except Exception:
                scores = None  # picking is a convenience; the results stand without it
        GLib.idle_add(self._on_morph_complete, params_list, None, scores)

    def _on_variation_done(self, variation: Variation, params: MorphParams, count: int):
        if variation.made_with is None:
            variation.made_with = dict(getattr(self, "_run_made_with", None) or
                                       self._made_with(variation.seed, self.source_path),
                                       seed=variation.seed)
        self.variations.append(variation)
        if not variation.preview:  # drafts are small; History keeps finished results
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
        picture = Gtk.Picture.new_for_paintable(pil_to_texture(thumb))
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
        if not self.is_busy and not self._phone_has_engine:
            # Background switching and Export work on the selected variation.
            self.engine.set_cache(variation.cache)
            image = self._recomposite(bg_mode) or variation.image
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

    def _add_history(self, variation: Variation, source: Optional[Image.Image]):
        self.history.append((variation, source))
        if len(self.history) > HISTORY_MAX:
            self.history.pop(0)
        self._rebuild_history()
        threading.Thread(target=self._save_history_entry, args=(variation, source),
                         name="history-save", daemon=True).start()

    def _save_history_entry(self, variation: Variation, source: Optional[Image.Image]):
        """Keeps a History entry on disk: the result, a copy of its photo
        (for Compare) and what it was made with."""
        try:
            png = io.BytesIO()
            variation.image.save(png, format="PNG")
            extra = {}
            if source is not None:
                photo = source.convert("RGB")
                photo.thumbnail((1600, 1600))
                jpg = io.BytesIO()
                photo.save(jpg, format="JPEG", quality=90)
                extra["-photo.jpg"] = jpg.getvalue()
            self.history_store.add(png.getvalue(), {"seed": variation.seed, "made_with": variation.made_with},
                                   extra)
        except Exception:
            pass  # History still works for this session

    def _load_saved_history(self):
        """Reads History kept from earlier sessions (oldest first), off the main thread."""
        restored = []
        for entry in self.history_store.entries():
            try:
                with Image.open(entry["png"]) as opened:
                    image = opened.copy()
                source = None
                if "-photo.jpg" in entry["files"]:
                    with Image.open(entry["files"]["-photo.jpg"]) as opened:
                        source = opened.copy()
                meta = entry["meta"]
                seed = int(meta.get("seed") or 0)
                made_with = meta.get("made_with") if isinstance(meta.get("made_with"), dict) else None
                restored.append((Variation(image, None, seed, made_with), source))
            except Exception:
                continue
        if restored:
            GLib.idle_add(self._restore_history, restored)

    def _restore_history(self, restored):
        # Before anything made since starting, newest kept
        self.history = (restored + self.history)[-HISTORY_MAX:]
        self._rebuild_history()
        return False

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
            picture = Gtk.Picture.new_for_paintable(pil_to_texture(thumb))
            picture.set_size_request(THUMB_SIZE, THUMB_SIZE)
            btn = Gtk.Button()
            btn.set_child(picture)
            btn.set_tooltip_text(f"Seed {variation.seed}")
            btn.connect("clicked", self._on_history_clicked, index)
            self.history_flow.append(btn)
        self.history_btn.set_sensitive(bool(self.history))

    def _on_history_clicked(self, _btn, index: int):
        self.history_popover.popdown()
        if self.is_busy or self._phone_has_engine:
            self._say_busy()
            return
        variation, source = self.history[index]
        if variation not in self.variations:
            self._clear_variations()
        self.engine.set_cache(variation.cache)
        bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
        image = self._recomposite(bg_mode) or variation.image
        self._show_result(image, bg_mode, source=source)
        self._shown_made_with = variation.made_with
        if source is not None:
            self.output_canvas.set_compare_source(source)
        self.seed_spin.set_value(variation.seed)
        self.save_btn.set_sensitive(True)
        if variation.cache is None:
            # Kept from an earlier session: its layers are gone
            self._earlier_entry = (variation, source)
            self.earlier_banner.set_revealed(True)
            self.status_label.set_label(
                f"Showing a result from an earlier session (seed {variation.seed}). Save works; "
                "Morph Again makes it again to change its background or make it 3D."
            )
        else:
            self._hide_earlier_banner()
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

    def _label_variation_scores(self, scores: List[float], best: int):
        # The scores only order the results, so the tooltips give each one's place.
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        places = {index: place for place, index in enumerate(order, start=1)}
        ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
        thumb = self.var_strip.get_first_child()
        for index in range(len(scores)):
            if thumb is None:
                break
            variation = self.variations[index]
            noun = "Draft" if variation.preview else "Variation"
            place = ordinal.get(places[index], f"{places[index]}th")
            picked = " (picked)" if index == best else ""
            thumb.set_tooltip_text(
                f"{noun} {index + 1} (seed {variation.seed}): {place} of {len(scores)} "
                f"for toy look{picked}"
            )
            thumb = thumb.get_next_sibling()

    def _on_morph_complete(
        self, params_list: List[MorphParams], err: Optional[str],
        scores: Optional[List[float]] = None,
    ):
        self._leave_busy()
        best = None
        if scores and len(scores) == len(self.variations):
            # Show the most toy-like result instead of the first one.
            best = best_index(scores)
            self.selected_variation = best
            self._label_variation_scores(scores, best)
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
        if params_list[0].preview and best is not None:
            self.status_label.set_label(
                f"Made {done} drafts and picked draft {best + 1} (seed "
                f"{self.variations[best].seed}), the most toy-like. Click another to compare, "
                "then click Morph! to render it at full quality."
            )
        elif params_list[0].preview:
            self.status_label.set_label(
                f"Made {done} drafts. Click one below the result, then click Morph! "
                "to render it at full quality."
            )
        elif len(params_list) > 1 and best is not None:
            self.status_label.set_label(
                f"Made {done} variations and picked variation {best + 1}, the most toy-like. "
                "Click another to compare, then click 'Export PNG'."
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
        if self._working:
            self._say_busy()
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
        self._batch_upscale = self.upscale_switch.get_active()
        self._batch_settings = self._settings_dict()
        # With several Variations, each photo gets that many results and the
        # most toy-like is saved.
        if not self._enter_busy():
            return
        self._batch_variations = VARIATION_COUNTS[self.var_dropdown.get_selected()]
        self._clear_variations()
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

        tries = max(1, getattr(self, "_batch_variations", 1))
        for idx, path in enumerate(photos):
            name = os.path.basename(path)
            if cancel_event.is_set():
                break
            first_seed = random.randint(0, SEED_MAX) if random_seeds else base_params.seed

            GLib.idle_add(self.status_label.set_label, f"Batch {idx + 1}/{count}: {name}")
            try:
                photo = Image.open(path).convert("RGB")
                results = []
                for k in range(tries):
                    params = dataclasses.replace(base_params, seed=(first_seed + k) % (SEED_MAX + 1))
                    label = f"{name} ({k + 1}/{tries})" if tries > 1 else name

                    def update_step(step: int, total: int, idx=idx, k=k, label=label):
                        if cancel_event.is_set():
                            return
                        if tries > 1:  # the models are in place: fetch the picking model meanwhile
                            self.engine.prefetch_scorer()
                        done = idx + (k + step / float(total)) / tries
                        GLib.idle_add(self.progress.set_fraction, done / count)
                        GLib.idle_add(
                            self.status_label.set_label,
                            f"Batch {idx + 1}/{count}: {label} — step {step}/{total}",
                        )

                    out_img = self.engine.morph(
                        photo, params, step_cb=update_step, cancel_event=cancel_event
                    )
                    results.append((out_img, self.engine.get_cache(), params))
                if len(results) > 1:
                    GLib.idle_add(self.status_label.set_label,
                                  f"Batch {idx + 1}/{count}: picking the most toy-like of {name}...")
                    try:
                        scores = self.engine.toy_scores(
                            [r[0] for r in results], source=photo, keep_hair=is_person(base_params),
                            check_colours=checks_colours(base_params),
                            studio=studio_images([r[1] for r in results]),
                            status_cb=lambda msg, idx=idx: self._show_progress(
                                f"Batch {idx + 1}/{count}: {msg}", cancel_event),
                            cancel_event=cancel_event)
                        out_img, cache, params = results[best_index(scores)]
                    except Exception:
                        out_img, cache, params = results[0]  # picking is a convenience
                    self.engine.set_cache(cache)  # export and history use the kept result
                seed = params.seed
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
        if getattr(self, "_batch_variations", 1) > 1 and saved:
            message += f" Each is the most toy-like of {self._batch_variations}."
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

        reverting = [False]  # set while the row is put back, so that change is ignored

        def apply_processing(*_args):
            if reverting[0]:
                return
            chosen = device_keys[device_row.get_selected()]
            if not device_checked(chosen):
                # The first check of a GPU can take seconds: run it off the main thread.
                self.device_probing = True
                self._sync_work_state()
                self.status_label.set_label(f"Checking {dict(devices)[chosen]}...")

                def work():
                    if chosen == DEVICE_AUTO:  # probes each GPU until one works
                        resolve_device(DEVICE_AUTO)
                        problem = None
                    else:
                        problem = check_device(chosen)
                    GLib.idle_add(finish_check, chosen, problem)

                threading.Thread(target=work, daemon=True).start()
                return
            apply_choice(chosen, check_device(chosen))

        def finish_check(chosen, problem):
            self.device_probing = False
            self._sync_work_state()
            dialog_open = self._processing_rows is not None and self._processing_rows[1][0] is device_row
            if dialog_open and device_keys[device_row.get_selected()] == chosen:
                apply_choice(chosen, problem)
            else:  # the dialog was closed while checking: apply nothing
                self.status_label.set_label(self._ready_message())
            return False

        def apply_choice(chosen, problem):
            if problem:
                # PyTorch lists this GPU but can't run on it: keep the previous device.
                self.status_label.set_label(
                    f"{dict(devices)[chosen]} can't run morphs with this PyTorch build "
                    f"({problem}). Choose another device."
                )
                previous = device_keys.index(self.device_choice) if self.device_choice in device_keys else 0
                reverting[0] = True
                try:
                    device_row.set_selected(previous)
                finally:
                    reverting[0] = False
                return
            self.device_choice = chosen
            self.low_memory = memory_switch.get_active()
            if self.engine.configure(self.device_choice, self.low_memory):
                self.status_label.set_label(
                    f"Morphs will run on {self.engine.device_label()}. "
                    "Models reload on the next morph."
                )
            self._save_settings()

        device_row.connect("notify::selected", apply_processing)
        memory_switch.connect("notify::active", apply_processing)

        # Not one of _processing_rows: a new choice applies from the next photo,
        # so it can change while a morph runs.
        cutout_row = Adw.ComboRow(
            title="Photo cut-out",
            subtitle="Best keeps outlines most precise; Fast takes half the time on the CPU. "
                     "Automatic uses Fast on computers with 8 CPU threads or fewer.",
        )
        cutout_row.set_model(Gtk.StringList.new(CUTOUT_LABELS))
        cutout_row.set_selected(CUTOUT_CHOICES.index(self.cutout))

        def apply_cutout(*_args):
            self.cutout = CUTOUT_CHOICES[cutout_row.get_selected()]
            self.engine.cutout = self.cutout
            self._save_settings()

        cutout_row.connect("notify::selected", apply_cutout)
        processing.add(cutout_row)

        idle_row = Adw.ComboRow(
            title="Free memory when idle",
            subtitle="Unloads the AI models after a while without a morph; "
                     "the next morph takes a few seconds longer.",
        )
        idle_row.set_model(Gtk.StringList.new(FREE_IDLE_LABELS))
        idle_row.set_selected(FREE_IDLE_CHOICES.index(self.free_idle_minutes))

        def apply_idle(*_args):
            self.free_idle_minutes = FREE_IDLE_CHOICES[idle_row.get_selected()]
            if not self.is_busy and not self.phone_morphing:
                self._start_idle_timer()
            self._save_settings()

        idle_row.connect("notify::selected", apply_idle)
        processing.add(idle_row)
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
            if self.is_busy or self._phone_has_engine or not self.engine.has_cache():
                return  # the next morph uses them
            self.status_label.set_label("Updated the result with the new output settings.")
            bg_mode = BG_MODE_KEYS[self.bg_dropdown.get_selected()]
            image = self._recomposite(bg_mode)
            if image is not None:
                self._show_result(image, bg_mode, source=self._result_source)

        size_row.connect("notify::selected", apply_output)
        edge_scale.connect("value-changed", apply_output)
        page.add(output)

        updates = Adw.PreferencesGroup(title="Updates")
        updates_row, updates_switch = make_switch_row(
            "Check for updates",
            "Once a day, ask GitHub whether a newer version is out. "
            "Your photos and settings never leave your computer.",
            self.check_updates,
        )
        updates.add(updates_row)

        def apply_updates(*_args):
            self.check_updates = updates_switch.get_active()
            self._save_settings()

        updates_switch.connect("notify::active", apply_updates)
        page.add(updates)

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

    # ------------------------------------------------------------ updates

    def _maybe_check_for_updates(self) -> bool:
        if self.check_updates and time.time() - self.last_update_check >= updater.CHECK_INTERVAL:
            self.check_for_updates(manual=False)
        return False  # a one-off timeout

    def check_for_updates(self, manual: bool):
        """Asks GitHub for the latest release, off the main thread."""
        if self._checking_update:
            if manual:
                self.status_label.set_label("Already checking for updates.")
            return
        self._checking_update = True
        if manual:
            self.status_label.set_label("Checking for updates...")

        def work():
            try:
                release, error = updater.fetch_latest(), None
            except updater.UpdateError as exc:
                release, error = None, str(exc)
            except Exception as exc:  # anything unexpected must still reach the window
                release, error = None, f"an unexpected error ({type(exc).__name__})"
            GLib.idle_add(self._on_update_checked, release, error, manual)

        threading.Thread(target=work, daemon=True).start()

    def _on_update_checked(self, release: Optional[updater.Release], error: Optional[str],
                           manual: bool) -> bool:
        self._checking_update = False
        # Counted even when it failed, so an offline machine tries once a day, not every start.
        self.last_update_check = time.time()
        if release is None:
            self._save_settings()
            if manual:  # automatic checks fail quietly and try again tomorrow
                self.status_label.set_label(f"Couldn't check for updates: {error}.")
            return False
        if updater.is_newer(release.version, __version__):
            self._show_update(release)
            if manual:
                self.open_update_dialog()
        else:
            self.available_release = None
            self.update_banner.set_revealed(False)
            if manual:
                self.status_label.set_label(f"Vinyl-Morph {__version__} is the latest version.")
        self._save_settings()
        return False

    def _show_update(self, release: updater.Release):
        self.available_release = release
        self.update_banner.set_title(f"Vinyl-Morph {release.version} is available")
        self.update_banner.set_revealed(True)

    def _open_uri(self, uri: str) -> bool:
        """Opens a link or file in its default app; says so when that fails."""
        try:
            Gio.AppInfo.launch_default_for_uri(uri, None)
            return True
        except GLib.Error as exc:
            self.status_label.set_label(f"Couldn't open {uri}: {exc.message}.")
            return False

    def open_update_dialog(self):
        release = self.available_release
        if release is None:
            return
        kind = updater.install_kind()
        asset = updater.asset_for(release, kind)
        notes = updater.plain_notes(release.notes)
        installable = updater.can_install(kind, release)
        if installable:
            asset = updater.package_asset(release, kind)
            how = (f"Vinyl-Morph can download {asset[0]}, check it, and install it. "
                   "Your system asks for your password.")
        else:
            how = updater.instructions(kind, release)
        body = f"{how}\n\n{notes}".strip()
        responses = [("later", "Later", None), ("notes", "Release Notes", None)]
        if installable:
            responses.append(("install", "Install", "suggested"))
        elif kind == updater.KIND_APPIMAGE and asset:
            responses.append(("install", "Download and Install", "suggested"))
        elif kind in (updater.KIND_DEB, updater.KIND_RPM, updater.KIND_FLATPAK) and asset:
            responses.append(("download", "Download", "suggested"))

        def chosen(response: str):
            if response == "notes" and release.page_url:
                self._open_uri(release.page_url)
            elif response in ("install", "download") and asset:
                self._start_update_download(kind, release, asset, install=installable)

        present_choice(self, f"Update to Vinyl-Morph {release.version}", body, responses, chosen)

    def _start_update_download(self, kind: str, release: updater.Release, asset, install: bool = False):
        name, url = asset
        if kind == updater.KIND_FLATPAK:
            # The sandbox can't write to Downloads: let the browser fetch the bundle.
            if self._open_uri(url):
                self.status_label.set_label(
                    f"Downloading {name} in your browser. When it's done, install it with: "
                    f"flatpak install --user ~/Downloads/{name}"
                )
            return
        if self._downloading_update:
            self.status_label.set_label("The update is already downloading.")
            return
        appimage = os.environ.get("APPIMAGE")
        if kind == updater.KIND_APPIMAGE and not appimage:
            self.status_label.set_label("Couldn't find this AppImage's file to update it.")
            return
        self._downloading_update = True
        if kind == updater.KIND_APPIMAGE:
            dest = appimage + ".new"  # beside it, so the swap is one rename
        elif install:  # installed from here, then removed: no need to keep it in Downloads
            folder = os.path.join(GLib.get_user_cache_dir(), "vinyl-morph", "updates")
            os.makedirs(folder, exist_ok=True)
            dest = os.path.join(folder, name)
        else:
            dest = os.path.join(updater.download_folder(), name)
        self.status_label.set_label(f"Downloading Vinyl-Morph {release.version}...")
        shown = [-1]

        def progress(done: int, total: int):
            percent = done * 100 // total if total else -1
            if percent != shown[0]:  # one status update per percent, not per chunk
                shown[0] = percent
                GLib.idle_add(self.status_label.set_label,
                              f"Downloading Vinyl-Morph {release.version}... {percent}%")

        def work():
            try:
                updater.download(url, dest, progress)
                if kind == updater.KIND_APPIMAGE:
                    updater.replace_appimage(dest, appimage)
                elif install:
                    try:
                        updater.verify_digest(dest, release.digests.get(name))
                        GLib.idle_add(self.status_label.set_label,
                                      f"Installing Vinyl-Morph {release.version}...")
                        updater.install_package(updater.install_command(kind, dest))
                    finally:
                        os.remove(dest)
                error = None
            except updater.UpdateError as exc:
                error = str(exc)
            except Exception as exc:  # anything unexpected must still reach the window
                error = f"an unexpected error ({type(exc).__name__})"
            GLib.idle_add(self._on_update_downloaded, kind, release, dest, error, install)

        threading.Thread(target=work, daemon=True).start()

    def _on_update_downloaded(self, kind: str, release: updater.Release, dest: str,
                              error: Optional[str], install: bool = False) -> bool:
        self._downloading_update = False
        if error:
            self.status_label.set_label(f"Couldn't update: {error}.")
            return False
        if install:
            self.available_release = None
            self.update_banner.set_revealed(False)
            self._save_settings()
            self.status_label.set_label(
                f"Updated to Vinyl-Morph {release.version}. Restart Vinyl-Morph to use it.")
            self._offer_restart(release)
        elif kind == updater.KIND_APPIMAGE:
            # Installed: no banner, now or after the restart.
            self.available_release = None
            self.update_banner.set_revealed(False)
            self._save_settings()
            self.status_label.set_label(
                f"Updated to Vinyl-Morph {release.version}. Restart Vinyl-Morph to use it."
            )
        elif self._open_uri(GLib.filename_to_uri(dest, None)):
            # The banner stays until the package is installed and this version is replaced.
            self.status_label.set_label(
                f"Downloaded {os.path.basename(dest)} to {os.path.dirname(dest)} and opened it "
                "in your software installer."
            )
        return False

    def _offer_restart(self, release: updater.Release):
        """After installing: restart into the new version now, unless a morph runs."""
        launcher = shutil.which("vinyl-morph")
        if self._working or not launcher:
            return

        def chosen(response: str):
            if response != "restart" or self._working:
                return
            try:
                subprocess.Popen([launcher], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as exc:
                self.status_label.set_label(
                    f"Couldn't restart ({exc.strerror or exc}). Start Vinyl-Morph again yourself.")
                return
            self.get_application().quit()

        present_choice(self, f"Vinyl-Morph {release.version} is installed",
                       "Restart now to use it? The current result isn't kept.",
                       [("later", "Later", None), ("restart", "Restart Now", "suggested")], chosen)

    # ------------------------------------------------------- phone access

    def _start_phone_access(self) -> Optional[str]:
        """Starts the phone web page; an error message if it can't."""
        if self.phone_server is not None:
            return None

        def changed(job):  # from the phone worker thread
            GLib.idle_add(self._on_phone_job_changed, job is not None)

        service = webui.MorphService(
            self.engine, can_start=lambda: not (self.mask_loading or self.device_probing),
            on_change=changed, engine_lock=self.engine_lock,
            store=results_store.ResultStore(os.path.join(results_store.data_dir(), "phone"), webui.KEEP_JOBS))
        try:
            tls = webui.ensure_certificate(CONFIG_DIR, webui.local_address()) if self.phone_https else None
            self.phone_server = webui.PhoneServer(service, port=webui.DEFAULT_PORT,
                                                  base_params=self._phone_base_params, tls=tls,
                                                  discovery_port=webui.DISCOVERY_PORT)
        except webui.CertificateError as exc:
            service.stop()
            return f"{exc}. Turn off Encrypt the connection, or install it."
        except OSError as exc:
            service.stop()
            return (f"Port {webui.DEFAULT_PORT} is in use by another program "
                    f"({exc.strerror or exc}). Close it, or use vinyl-morph --cli --serve --port N.")
        self.phone_server.start()
        return None

    def _phone_base_params(self) -> MorphParams:
        """The window's look settings for a phone's morph (gloss, seams, LoRA...).
        Called from the web server's threads: the widgets are read on the main
        thread."""
        box: Dict[str, MorphParams] = {}
        done = threading.Event()

        def grab():
            try:
                box["params"] = dataclasses.replace(self._collect_params(seed=-1), subject_mask=None)
            finally:
                done.set()
            return False

        if threading.current_thread() is threading.main_thread():
            grab()
        else:
            GLib.idle_add(grab)
            done.wait(5)
        return box.get("params") or MorphParams()

    def _stop_phone_access(self):
        if self.phone_server is not None:
            self.phone_server.stop()  # also cancels a phone morph that is running
            self.phone_server = None

    def _on_phone_job_changed(self, morphing: bool) -> bool:
        self.phone_morphing = morphing
        if morphing:
            self._stop_idle_timer()
        elif not self.is_busy:
            self._start_idle_timer()
        if (not morphing and not self.is_busy and not self._phone_has_engine
                and 0 <= self.selected_variation < len(self.variations)):
            # A variation picked during the phone's morph: export and background
            # switches work on it from now on.
            self.engine.set_cache(self.variations[self.selected_variation].cache)
        if morphing:
            self.status_label.set_label("Morphing a photo from your phone...")
        elif self.status_label.get_label() in ("Morphing a photo from your phone...", PHONE_BUSY_MESSAGE):
            self.status_label.set_label("Your phone's morph is done.")
        self._sync_work_state()
        self._sync_phone_rows()
        return False

    def _draw_phone_qr(self, _area, cr, width: int, height: int):
        if self.phone_server is not None:
            draw_qr(cr, width, height, self.phone_server.url())


    def _sync_phone_rows(self):
        if self._phone_rows is None:
            return
        switch, address_row, pin_row, state_row = self._phone_rows
        on = self.phone_server is not None
        if switch.get_active() != on:
            switch.set_active(on)
        for row in (address_row, pin_row):
            row.set_visible(on)
        self._phone_qr_group.set_visible(on)
        self._phone_qr.queue_draw()
        state_row.set_visible(on or bool(self._phone_problem))
        if not on and self._phone_problem:
            state_row.set_subtitle(self._phone_problem)
        away = self.phone_server.away_url() if on else None
        if self._phone_away_row is not None:
            self._phone_away_row.set_visible(away is not None)
            if away:
                self._phone_away_row.set_subtitle(away)
        if on:
            address_row.set_subtitle(self.phone_server.url())
            pin_row.set_subtitle(self.phone_server.pin)
            state_row.set_subtitle(
                "Morphing a photo from a phone..." if self.phone_morphing else "Waiting for a photo")

    def new_phone_pin(self):
        """A new Phone Access PIN; phones logged in with the old one are logged out."""
        if self.phone_server is None:
            return
        self.phone_server.new_pin()
        self._sync_phone_rows()
        self.status_label.set_label("Made a new phone PIN. Phones need to enter it.")

    def open_phone_access(self):
        if self._phone_rows is not None:
            return  # already open
        self._phone_problem = None
        page = Adw.PreferencesPage()
        group = Adw.PreferencesGroup(
            title="Phone Access",
            description="Morph photos from your phone: open the address below in its browser, "
                        "on the same Wi-Fi network as this computer, and enter the PIN. This "
                        "computer does the morphing; the photo goes nowhere else.",
        )
        switch_row, switch = make_switch_row(
            "Allow phone access", "Until you turn it off or close Vinyl-Morph",
            self.phone_server is not None)
        address_row = Adw.ActionRow(title="Address")
        address_row.set_subtitle_selectable(True)
        copy_btn = Gtk.Button.new_from_icon_name("edit-copy-symbolic")
        copy_btn.set_valign(Gtk.Align.CENTER)
        copy_btn.set_tooltip_text("Copy the address")
        copy_btn.add_css_class("flat")
        copy_btn.connect("clicked", lambda _b: self.get_clipboard().set(address_row.get_subtitle()))
        address_row.add_suffix(copy_btn)
        away_row = Adw.ActionRow(title="Away from home (Tailscale)")
        away_row.set_subtitle_selectable(True)
        away_row.set_tooltip_text("A phone on your Tailscale network can open this address from anywhere")
        away_copy = Gtk.Button.new_from_icon_name("edit-copy-symbolic")
        away_copy.set_valign(Gtk.Align.CENTER)
        away_copy.set_tooltip_text("Copy the address")
        away_copy.add_css_class("flat")
        away_copy.connect("clicked", lambda _b: self.get_clipboard().set(away_row.get_subtitle()))
        away_row.add_suffix(away_copy)
        away_row.set_visible(False)
        pin_row = Adw.ActionRow(title="PIN")
        pin_row.set_subtitle_selectable(True)
        new_pin_btn = Gtk.Button.new_from_icon_name("view-refresh-symbolic")
        new_pin_btn.set_valign(Gtk.Align.CENTER)
        new_pin_btn.set_tooltip_text("Make a new PIN (phones then need to enter it)")
        new_pin_btn.add_css_class("flat")
        new_pin_btn.connect("clicked", lambda _b: self.new_phone_pin())
        pin_row.add_suffix(new_pin_btn)
        state_row = Adw.ActionRow(title="Status")
        https_row, https_switch = make_switch_row(
            "Encrypt the connection (HTTPS)",
            "Lets the phone share results. Its browser warns about this computer's own "
            "certificate the first time: choose to continue.",
            self.phone_https)
        for row in (switch_row, address_row, away_row, pin_row, state_row, https_row):
            group.add(row)
        page.add(group)
        self._phone_rows = (switch, address_row, pin_row, state_row)
        self._phone_away_row = away_row
        self._phone_https_switch = https_switch

        def https_toggled(*_args):
            if https_switch.get_active() == self.phone_https:
                return
            self.phone_https = https_switch.get_active()
            self._save_settings()
            if self.phone_server is not None:  # restart with the new scheme (and a new PIN)
                self._stop_phone_access()
                self.phone_morphing = False
                self._phone_problem = self._start_phone_access()
                if self._phone_problem:
                    self.status_label.set_label(self._phone_problem)
                self._sync_work_state()
            self._sync_phone_rows()

        https_switch.connect("notify::active", https_toggled)

        # The address as a QR code: the phone's camera opens the page.
        qr_group = Adw.PreferencesGroup(description="Or scan this with the phone's camera:")
        self._phone_qr = Gtk.DrawingArea(content_width=PHONE_QR_SIZE, content_height=PHONE_QR_SIZE,
                                         halign=Gtk.Align.CENTER)
        self._phone_qr.set_draw_func(self._draw_phone_qr)
        self._phone_qr.update_property([Gtk.AccessibleProperty.LABEL],
                                       ["QR code of the phone access address"])
        qr_group.add(self._phone_qr)
        page.add(qr_group)
        self._phone_qr_group = qr_group

        # The Android app: one scan downloads it. Shown whether or not access is on.
        apk_url = webui.android_apk_url()
        apk_group = Adw.PreferencesGroup(
            title="Android App",
            description="Scan this with an Android phone to download the app. It finds this "
                        "computer by itself and saves results to the phone's gallery. Android "
                        "asks once to allow installing from your browser.")
        apk_qr = Gtk.DrawingArea(content_width=PHONE_QR_SIZE, content_height=PHONE_QR_SIZE,
                                 halign=Gtk.Align.CENTER)
        apk_qr.set_draw_func(lambda _a, cr, w, h: draw_qr(cr, w, h, apk_url))
        apk_qr.update_property([Gtk.AccessibleProperty.LABEL],
                               ["QR code of the Android app download"])
        apk_group.add(apk_qr)
        page.add(apk_group)
        self._phone_apk_qr = apk_qr

        def toggled(*_args):
            want = switch.get_active()
            if want and self.phone_server is None:
                self._phone_problem = self._start_phone_access()
                if self._phone_problem:
                    self.status_label.set_label(self._phone_problem)
            elif not want and self.phone_server is not None:
                self._stop_phone_access()
                self.phone_morphing = False
                self._sync_work_state()
            self._sync_phone_rows()

        switch.connect("notify::active", toggled)
        self._sync_phone_rows()

        def forget_rows(*_args):
            self._phone_rows = None
            self._phone_away_row = None
            return False

        if hasattr(Adw, "PreferencesDialog"):  # libadwaita 1.5+
            dialog = Adw.PreferencesDialog(title="Phone Access")
            dialog.add(page)
            dialog.connect("closed", forget_rows)
            dialog.present(self)
        else:
            window = Adw.PreferencesWindow(transient_for=self, modal=True, title="Phone Access")
            window.add(page)
            window.connect("close-request", forget_rows)
            window.present()

    def open_about(self):
        details = dict(
            application_name="Vinyl-Morph",
            application_icon=APP_ID,
            version=__version__,
            developer_name="Gshoe2006",
            website=APP_WEBSITE,
            issue_url=f"{APP_WEBSITE}/issues",
            license_type=Gtk.License.GPL_3_0,
            comments="Morph photos of people and animals into glossy inflatable pool toys, "
                     "locally with Stable Diffusion.",
        )
        if hasattr(Adw, "AboutDialog"):  # libadwaita 1.5+
            Adw.AboutDialog(**details).present(self)
        else:
            Adw.AboutWindow(transient_for=self, modal=True, **details).present()



class ModelSetupWindow(Adw.Window):
    """First-time setup: downloads the AI models with a progress bar, so the
    first morph doesn't sit on a long download with only a status line."""

    def __init__(self, parent: "InflatoMorphWindow", missing):
        super().__init__(transient_for=parent, modal=True, title="Set Up Vinyl-Morph",
                         default_width=480, resizable=False)
        self.parent_window = parent
        self.missing = list(missing)
        self.files = None              # with sizes, once looked up
        self.cancel_event: Optional[threading.Event] = None
        self.in_background = False
        self.rate = downloads.Rate()

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12,
                      margin_top=12, margin_bottom=24, margin_start=24, margin_end=24)
        icon = Gtk.Image.new_from_icon_name("folder-download-symbolic")
        icon.set_pixel_size(64)
        icon.add_css_class("dim-label")
        self.heading = Gtk.Label(label="Download the AI Models", wrap=True)
        self.heading.add_css_class("title-2")
        self.body = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER, max_width_chars=48)
        self.bar = Gtk.ProgressBar(visible=False)
        self.detail = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER, visible=False,
                                ellipsize=Pango.EllipsizeMode.MIDDLE, max_width_chars=52)
        self.detail.add_css_class("dim-label")
        self.detail.add_css_class("caption")
        buttons = Gtk.Box(spacing=12, halign=Gtk.Align.CENTER, margin_top=6, homogeneous=True)
        self.secondary = Gtk.Button()
        self.primary = Gtk.Button()
        self.primary.add_css_class("suggested-action")
        for b in (self.secondary, self.primary):
            b.add_css_class("pill")
            buttons.append(b)
        self.secondary.connect("clicked", lambda _b: self._on_secondary())
        self.primary.connect("clicked", lambda _b: self._on_primary())
        for w in (icon, self.heading, self.body, self.bar, self.detail, buttons):
            box.append(w)
        view = Adw.ToolbarView()
        view.add_top_bar(Adw.HeaderBar(show_title=False))
        view.set_content(box)
        self.set_content(view)
        self.connect("close-request", self._on_close_request)
        self.state = ""
        if self.missing:
            self._show_checking()
        else:
            self._show_done(already=True)

    # The window's states: checking -> ready -> downloading -> done (or failed).

    def _set_buttons(self, secondary: Optional[str], primary: Optional[str]):
        self.secondary.set_visible(secondary is not None)
        self.secondary.set_label(secondary or "")
        self.primary.set_visible(primary is not None)
        self.primary.set_label(primary or "")
        if primary:
            self.set_default_widget(self.primary)

    def _where(self) -> str:
        home = os.path.expanduser("~")
        path = downloads.hub_cache_dir()
        return "~" + path[len(home):] if path.startswith(home) else path

    def _show_checking(self):
        self.state = "checking"
        self.body.set_label(
            "Vinyl-Morph makes the toys on this computer, so it needs its AI models first. "
            "They're downloaded once and kept in " + self._where() + ".\n\n"
            "Checking how much there is to download...")
        self.bar.set_visible(False)
        self.detail.set_visible(False)
        self._set_buttons("Later", None)
        missing = self.missing

        def work():
            try:
                files, error = downloads.fill_sizes(missing), None
            except Exception as exc:  # no connection
                files, error = None, exc
            GLib.idle_add(self._on_checked, files, error)

        threading.Thread(target=work, daemon=True).start()

    def _on_checked(self, files, error):
        if self.state != "checking":
            return False
        if error is not None:
            self._show_failed("Couldn't reach Hugging Face, where the models come from. "
                              "Check the internet connection and try again.", error)
            return False
        self.files = files
        total = sum(f.size for f in files)
        if not files or total == 0:
            self._show_done(already=True)
            return False
        self.state = "ready"
        self.body.set_label(
            "Vinyl-Morph makes the toys on this computer, so it needs its AI models first: "
            f"about {downloads.gigabytes(total)}, downloaded once and kept in {self._where()}.\n\n"
            "If you'd rather wait, they download the first time you morph. The model that "
            "picks the best of several variations (1.7 GB) downloads the first time you make more than one.")
        self._set_buttons("Later", "Download")
        return False

    def _start(self):
        self.state = "downloading"
        self.heading.set_label("Downloading the AI Models")
        self.body.set_label("You can use Vinyl-Morph while they download; morphing starts "
                            "once they're here.")
        self.bar.set_fraction(0.0)
        self.bar.set_visible(True)
        self.detail.set_label("Starting...")
        self.detail.set_visible(True)
        self._set_buttons("Cancel", "Hide")
        self.cancel_event = threading.Event()
        cancel, files = self.cancel_event, self.files

        def progress(done, total, label):
            GLib.idle_add(self._on_progress, done, total, label)

        def work():
            error = None
            try:
                downloads.download(files, progress, cancel)
            except downloads.DownloadCancelled:
                return
            except Exception as exc:  # noqa: BLE001 - shown in the window
                error = exc
            GLib.idle_add(self._on_finished, error)

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, done, total, label):
        if self.state != "downloading":
            return False
        self.rate.add(done)
        text = downloads.describe(done, total, self.rate.per_second())
        self.bar.set_fraction(done / max(1, total))
        self.detail.set_label(f"{text}\n{label}" if label else text)
        if self.in_background:
            self.parent_window.show_setup_progress(f"Downloading the AI models: {text}")
        return False

    def _on_finished(self, error):
        if self.state != "downloading":
            return False
        if error is not None:
            self._show_failed("The download stopped. Check the internet connection and try "
                              "again; it carries on where it left off.", error)
            if self.in_background:
                self.in_background = False
                self.present()
            return False
        if self.in_background:
            self.parent_window.show_setup_progress("The AI models are downloaded: ready to morph.")
            self.state = "done"
            self.destroy()
            return False
        self._show_done(already=False)
        return False

    def _show_failed(self, message: str, error):
        print(f"model download failed: {error}")
        self.state = "failed"
        self.heading.set_label("Download the AI Models")
        self.body.set_label(message)
        self.detail.set_label(str(error))
        self.detail.set_visible(True)
        self.bar.set_visible(False)
        self._set_buttons("Later", "Try Again")

    def _show_done(self, already: bool):
        self.state = "done"
        self.heading.set_label("Ready to Morph")
        self.body.set_label("All the AI models are on this computer." if already else
                            "The AI models are downloaded. Open a photo to make your first toy.")
        self.bar.set_visible(False)
        self.detail.set_visible(False)
        self._set_buttons(None, "Close" if already else "Open a Photo")

    def _on_primary(self):
        if self.state == "ready":
            self._start()
        elif self.state == "downloading":   # Hide: carry on in the background
            self.in_background = True
            self.set_visible(False)
        elif self.state == "failed":
            self.missing = self.parent_window.engine.missing_downloads()
            if self.missing:
                self._show_checking()
            else:
                self._show_done(already=False)
        else:
            opening = self.primary.get_label() == "Open a Photo"
            self.close()
            if opening:
                self.parent_window.activate_action("win.open", None)

    def _on_secondary(self):
        if self.state == "downloading" and self.cancel_event is not None:
            self.cancel_event.set()
            self.parent_window.show_setup_progress(
                "Stopped the model download; the rest downloads when you morph.")
        self.state = "closed"
        self.destroy()

    def _on_close_request(self, *_args):
        if self.state == "downloading":   # closing the window hides it
            self._on_primary()
            return True
        self.state = "closed"
        return False


def present_choice(parent: Gtk.Window, heading: str, body: str, responses, on_response) -> None:
    """A dialog with buttons: Adw.AlertDialog (libadwaita 1.5+) or
    Adw.MessageDialog. responses are (id, label, "suggested" or None); the
    first one is what Escape or closing the dialog picks."""
    if hasattr(Adw, "AlertDialog"):
        dialog = Adw.AlertDialog(heading=heading, body=body)
    else:
        dialog = Adw.MessageDialog(transient_for=parent, modal=True, heading=heading, body=body)
    for response_id, label, appearance in responses:
        dialog.add_response(response_id, label)
        if appearance == "suggested":
            dialog.set_response_appearance(response_id, Adw.ResponseAppearance.SUGGESTED)
            dialog.set_default_response(response_id)
    dialog.set_close_response(responses[0][0])
    dialog.connect("response", lambda _d, response: on_response(response))
    if hasattr(Adw, "AlertDialog"):
        dialog.present(parent)
    else:
        dialog.present()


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


SHORTCUTS = {
    "win.open": ["<Control>o"],
    "win.export": ["<Control>e"],
    "win.morph": ["<Control>Return"],
    "win.cancel": ["Escape"],
    "win.paste": ["<Control>v"],
    "win.preferences": ["<Control>comma"],
}


def ensure_app_icon():
    """Makes the app icon findable when running from a source checkout, where
    no installer has copied vinyl-morph.svg into the icon theme."""
    display = Gdk.Display.get_default()
    if display is None:
        return
    theme = Gtk.IconTheme.get_for_display(display)
    if theme.has_icon(APP_ID):
        return
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vinyl-morph.svg")
    if not os.path.isfile(src):
        return
    cache = os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vinyl-morph", "icons"
    )
    try:
        os.makedirs(cache, exist_ok=True)
        dest = os.path.join(cache, f"{APP_ID}.svg")
        with open(src, "rb") as f_in, open(dest, "wb") as f_out:
            f_out.write(f_in.read())
    except OSError:
        return  # only the icon is missing; never block the app over it
    theme.add_search_path(cache)  # icons placed directly in a search path are found by name


class InflatoMorphApp(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID)
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        for action, accels in SHORTCUTS.items():
            self.set_accels_for_action(action, accels)

    def do_activate(self):
        win = self.props.active_window
        if not win:
            ensure_app_icon()
            win = InflatoMorphWindow(self)
        win.present()


if __name__ == "__main__":
    app = InflatoMorphApp()
    app.run(None)
