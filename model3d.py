"""3D models of a morphed toy: a puffy relief mesh built from its depth, saved
as GLB or STL, and software renders of it for still photos and turntable videos.

Only the front of the toy is known. The front surface follows the depth
estimate of the result; the back is a smooth rounded copy of the outline, so
from behind the model looks like a thick inflated relief. Uses numpy and PIL
only; videos other than GIF and WebP are encoded by the ffmpeg program.
"""
import io
import json
import math
import os
import shutil
import struct
import subprocess
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

MESH_MAX_SIDE = 384         # grid cells along the longer side of the exported mesh
TEXTURE_MAX_SIDE = 1024     # height of each half of the texture atlas
GLB_HEIGHT_M = 0.3          # a 30 cm tall toy in Blender and viewers
STL_HEIGHT_MM = 100.0       # a 10 cm tall print
BACK_DEPTH = 0.85           # the back bulges a little less than the front
BACK_GRID = 96             # rows of the coarse grid the back's colours are worked out on
BACK_COLOURS = 6           # colours of vinyl on the back
BACK_EDGE = 0.06           # the sides whose colours the back takes: this far in (of the height)
BACK_FEATURE = 7           # patches smaller than about this many grid cells are painted over
BACK_SHAPE = 0.6           # how much of the front's broad shape the back mirrors
                            # (a pooltoy is about as round behind as in front; faces don't show)
PUFF_REACH = 0.8            # how far in from the outline the balloon keeps rising
SEAM_SLOPE = 2.0            # steepest rise from the seam, in cells per cell (about 63 degrees)
SEAM_BLUR = 3.0             # cells the distance is smoothed over for the seam's taper
SEAM_SMOOTHING = 12         # rounds of averaging the shading along the seam with its neighbours

# The front and back don't meet at a pinched edge: a rounded band joins them,
# so the side is a smooth curve with nothing to catch the light as a line.
EDGE_HALF = 3.0             # the band's half height, in cells: the front sits this far forward
EDGE_START = 45.0           # degrees round the band's curve where it leaves the front
EDGE_RINGS = 8              # rows of vertices across the band (even: the colours change at the middle)
EDGE_RELAX = 6              # cells in from the outline whose heights are evened out
EDGE_RELAX_ROUNDS = 6       # rounds of averaging them with their neighbours
EDGE_SOFTEN = 4             # cells in from the outline whose shading is smoothed into the band's
EDGE_SOFTEN_ROUNDS = 12     # rounds of averaging that shading with its neighbours
EDGE_COLOUR_INSET = 4.0     # cells in from the outline the side's colours are taken from
EDGE_COLOUR_SPAN = 8        # cells over which that eases back to each cell's own colour
BACKFACE_SLACK = 0.25       # how far past side-on a point may face and still be drawn
MOTION_SPIN = "spin"        # one full turn
MOTION_SWAY = "sway"        # rock side to side, keeping the guessed back out of view
MOTIONS = (MOTION_SPIN, MOTION_SWAY)
SWAY_DEGREES = 40.0
VIDEO_EXTENSIONS = (".mp4", ".webm", ".gif", ".webp")
FFMPEG_EXTENSIONS = (".mp4", ".webm")
VIDEO_BACKGROUND = (34, 36, 40)  # the studio background of the 2D results


class VideoError(RuntimeError):
    """A turntable video couldn't be written (for example, no ffmpeg for MP4)."""


@dataclass
class ToyRelief:
    """Heights of the toy's two surfaces on a grid, in grid cells.

    The front surface is at z = +front, the back at z = -back. Only cells in
    `mask` belong to the toy. `atlas` holds the front colours on its left half
    and the softened colours used for the back on its right half.
    """
    front: np.ndarray
    back: np.ndarray
    mask: np.ndarray
    atlas: Image.Image
    coverage: Optional[np.ndarray] = None  # soft 0-1 outline, for a smooth edge


@dataclass
class ReliefMesh:
    positions: np.ndarray   # (V, 3) float32, y up, z towards the viewer; height 1
    uvs: np.ndarray         # (V, 2) float32 into the atlas
    quads: np.ndarray       # (Q, 4) int: top-left, top-right, bottom-left, bottom-right
    triangles: np.ndarray   # (T, 3) uint32, counter-clockwise from outside
    atlas: Image.Image
    normals: Optional[np.ndarray] = None  # (V, 3) float32; worked out from the shape if None


def mesh_normals(mesh: ReliefMesh) -> np.ndarray:
    return mesh.normals if mesh.normals is not None else vertex_normals(mesh.positions, mesh.triangles)


# ---------------------------------------------------------------- helpers

def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D float array (edges repeat)."""
    if sigma <= 0.05:
        return a.astype(np.float32, copy=True)
    radius = max(1, int(math.ceil(sigma * 3)))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps = (taps / taps.sum()).astype(np.float32)
    out = a.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for k, w in enumerate(taps):
            acc += w * (padded[k:k + n] if axis == 0 else padded[:, k:k + n])
        out = acc
    return out


def _distance_inside(mask: np.ndarray) -> np.ndarray:
    """Distance in cells from each cell of `mask` to the nearest cell outside it
    (8-neighbour chamfer; the area beyond the grid counts as outside)."""
    big = np.float32(1e9)
    d = np.where(np.pad(mask, 1), big, np.float32(0)).astype(np.float32)
    steps = ((0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142))
    for _ in range(max(mask.shape)):
        prev = d
        d = d.copy()
        for dy, dx, cost in steps:
            shifted = np.roll(np.roll(prev, dy, axis=0), dx, axis=1) + cost
            np.minimum(d, shifted, out=d)
        if np.array_equal(d, prev):
            break
    return d[1:-1, 1:-1]


def _fine_distance(alpha_crop: Image.Image, grid_w: int, grid_h: int) -> Optional[np.ndarray]:
    """Distance to the outline in grid cells, measured on a 4x finer grid so it
    is smooth to a fraction of a cell (the balloon profile is steep at the
    edge and shows any staircase). None without scipy."""
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        return None
    k = 4
    fine = np.asarray(alpha_crop.resize((grid_w * k, grid_h * k), Image.Resampling.BILINEAR)) >= 128
    d = distance_transform_edt(np.pad(fine, 1))[1:-1, 1:-1] / k
    return d.reshape(grid_h, k, grid_w, k).mean(axis=(1, 3)).astype(np.float32)


def back_colours(front: Image.Image, alpha: Optional[Image.Image] = None, person: bool = False,
                 face: Optional[Tuple[int, int, int, int]] = None) -> Image.Image:
    """Colours for the guessed back. The front's colours near the outline (its
    sides) spread inwards, so the back is the toy's body colour and meets the
    front without a line at the seam; the face, a white chest or markings in the
    middle of the front don't show through. Worked out on a coarse grid as a
    few flat colours, like vinyl panels, with soft joins.

    A person (person) is dressed the same at the back, and their arms at the
    sides would spread skin over the shirt: the back takes the front's flat
    colours, except the face (`face`, a box in front's pixels), which takes
    the colours around it, the hair."""
    w, h = front.size
    gh = BACK_GRID
    gw = max(1, round(w * gh / h))
    inside = None
    if alpha is not None:
        inside = np.asarray(alpha.convert("L").resize((gw, gh), Image.Resampling.BOX)) >= 128
        if not inside.any():
            inside = None
    small = front.convert("RGB").resize((gw, gh), Image.Resampling.BOX)
    if person and inside is not None:
        # The few colours come from the toy alone: a thin person leaves most of
        # the picture to the backdrop, and the jeans, hair and skin merged into
        # its greys. (Animals fill more of it, and came out patchier this way.)
        small = fill_outside(front, alpha).resize((gw, gh), Image.Resampling.BOX)
        pixels = Image.fromarray(np.asarray(small)[inside].reshape(1, -1, 3))
        palette = pixels.quantize(colors=BACK_COLOURS, method=Image.Quantize.MEDIANCUT,
                                  dither=Image.Dither.NONE)
        panels = small.quantize(palette=palette, dither=Image.Dither.NONE)
    else:
        panels = small.quantize(colors=BACK_COLOURS, method=Image.Quantize.MEDIANCUT,
                                dither=Image.Dither.NONE)
    for _ in range(2):
        panels = panels.filter(ImageFilter.ModeFilter(BACK_FEATURE))
    colours = np.asarray(panels.convert("RGB"), dtype=np.float32)
    if person:
        if face is not None and inside is not None:
            colours = _cover_face(colours, inside, face, gw / float(w), gh / float(h))
    elif inside is not None:
        # The sides: the toy within BACK_EDGE of its outline.
        band = max(1, round(gh * BACK_EDGE))
        core = Image.fromarray((inside * 255).astype(np.uint8)).filter(
            ImageFilter.MinFilter(2 * band + 1))
        side = inside & ~(np.asarray(core) > 0)
        if side.any():
            weight = side.astype(np.float32)
            spread = max(2.0, gh * 0.25)
            total = _blur(weight, spread)
            field = np.stack([_blur(colours[..., c] * weight, spread) for c in range(3)], -1)
            field = field / np.maximum(total, 1e-6)[..., None]
            # Far from any side (a huge toy), fall back to the panel colours.
            trust = np.clip(total / max(1e-6, float(total[inside].max()) * 0.15), 0, 1)
            field = trust[..., None] * field + (1 - trust[..., None]) * colours
            # Mixed sides (orange and white) would average to beige: each spot
            # takes the side colour nearest to the mix instead, as flat panels.
            palette = np.unique(colours[side].reshape(-1, 3), axis=0)
            nearest = ((field[..., None, :] - palette) ** 2).sum(-1).argmin(-1)
            colours = np.where(side[..., None], colours, palette[nearest])
    flat = Image.fromarray(np.clip(colours, 0, 255).astype(np.uint8)).resize(
        (w, h), Image.Resampling.BILINEAR)
    return flat.filter(ImageFilter.GaussianBlur(max(1.0, h * 0.012)))


def _cover_face(colours: np.ndarray, inside: np.ndarray, face: Tuple[int, int, int, int],
                sx: float, sy: float) -> np.ndarray:
    """colours with the face (a box, scaled to the grid by sx, sy) painted
    over in the hair's flat colours: those above and beside it that aren't
    the face's own (skin)."""
    gh, gw = inside.shape
    fw, fh = (face[2] - face[0]) * sx, (face[3] - face[1]) * sy
    # The box hugs the eyes to the mouth: take in the forehead, cheeks and chin.
    x0, x1 = max(0, int(face[0] * sx - 0.15 * fw)), min(gw, int(np.ceil(face[2] * sx + 0.15 * fw)))
    y0, y1 = max(0, int(face[1] * sy - 0.25 * fh)), min(gh, int(np.ceil(face[3] * sy + 0.2 * fh)))
    covered = np.zeros_like(inside)
    covered[y0:y1, x0:x1] = True
    covered &= inside
    if not covered.any():
        return colours
    keys = colours[..., 0] * 65536 + colours[..., 1] * 256 + colours[..., 2]
    # The skin: the commonest colour in the middle of the box (hair reaches in
    # at its sides).
    cx, cy = (face[0] + face[2]) / 2 * sx, (face[1] + face[3]) / 2 * sy
    rx, ry = max(1, int(fw / 4)), max(1, int(fh / 4))
    centre = keys[max(0, int(cy) - ry):int(cy) + ry + 1, max(0, int(cx) - rx):int(cx) + rx + 1]
    values, counts = np.unique(centre if centre.size else keys[covered], return_counts=True)
    skin = values[counts.argmax()]
    # The hair: beside and above the face, down to the chin (not the neck).
    hair = inside & ~covered & (keys != skin)
    hair[y1:] = False
    reach = max(2, int(round(0.6 * max(fw, fh))))
    near = np.zeros_like(inside)
    near[max(0, y0 - reach):y1, max(0, x0 - reach):min(gw, x1 + reach)] = True
    hair &= near
    if not hair.any():  # bald, or a hat in the skin's colour: leave the face's colours
        return colours
    spread = max(1.5, 0.5 * max(fw, fh))
    weight = hair.astype(np.float32)
    total = _blur(weight, spread)
    field = np.stack([_blur(colours[..., c] * weight, spread) for c in range(3)], -1)
    field = field / np.maximum(total, 1e-6)[..., None]
    palette = np.unique(colours[hair].reshape(-1, 3), axis=0)
    nearest = ((field[..., None, :] - palette) ** 2).sum(-1).argmin(-1)
    return np.where(covered[..., None], palette[nearest], colours)


def fill_outside(rgb: Image.Image, mask: Image.Image) -> Image.Image:
    """Spreads the toy's edge colours over the background, so textures sampled
    at the outline never pick up the studio backdrop."""
    m = (np.asarray(mask.convert("L"), dtype=np.float32) >= 128).astype(np.float32)
    if m.min() >= 1.0 or m.max() <= 0.0:
        return rgb.convert("RGB")
    colour = np.asarray(rgb.convert("RGB"), dtype=np.float32)
    out = colour * m[:, :, None]
    known = m.copy()
    size = max(m.shape)
    radius = 2.0
    while known.min() < 1.0 and radius < size:
        mask_img = Image.fromarray((known * 255).astype(np.uint8), "L")
        col_img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
        weight = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255
        spread = np.asarray(col_img.filter(ImageFilter.GaussianBlur(radius)), np.float32)
        fill = (known < 1.0) & (weight > 0.02)
        est = spread / np.maximum(weight, 1e-3)[:, :, None]
        out[fill] = est[fill]
        known[fill] = 1.0
        radius *= 2
    out[known < 1.0] = colour[m > 0].mean(axis=0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _pad(image: Image.Image, margin: int, clear: bool = False) -> Image.Image:
    """The image with `margin` pixels added on each side: zero for a cut-out
    (clear), else the edge pixels repeated."""
    a = np.asarray(image)
    pad = ((margin, margin), (margin, margin)) + ((0, 0),) * (a.ndim - 2)
    a = np.pad(a, pad, mode="constant") if clear else np.pad(a, pad, mode="edge")
    return Image.fromarray(a, mode=image.mode)


def _bbox(mask: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (int(max(0, xs.min() - margin)), int(max(0, ys.min() - margin)),
            int(min(w, xs.max() + 1 + margin)), int(min(h, ys.max() + 1 + margin)))


# ---------------------------------------------------------------- relief

def build_relief(
    rgb: Image.Image,
    alpha: Optional[Image.Image],
    depth: Optional[np.ndarray],
    max_side: int = MESH_MAX_SIDE,
    detail: float = 1.0,
    person: bool = False,
    face: Optional[Tuple[int, int, int, int]] = None,
) -> ToyRelief:
    """The toy as two height fields: a puffy pillow shape from its outline,
    with the front shaped further by `depth` (a depth estimate where larger is
    nearer, the same size as `rgb`). `detail` scales how much of the depth
    estimate shows on the front. person and face (a box in rgb's pixels)
    colour the back as back_colours says."""
    rgb = rgb.convert("RGB")
    if alpha is None:
        alpha = Image.new("L", rgb.size, 255)
    alpha = alpha.convert("L")
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.LANCZOS)
    full_mask = np.asarray(alpha) >= 128
    if not full_mask.any():
        raise ValueError("the result has no toy in it to build a model from")

    margin = max(2, int(max(rgb.size) * 0.01))
    # A toy cut off by the picture's edge (a tail, the shoulders of a close-up)
    # would end in a flat wall: with a clear border around the picture, the
    # cut puffs round like the rest of the outline.
    if full_mask[0].any() or full_mask[-1].any() or full_mask[:, 0].any() or full_mask[:, -1].any():
        rgb, alpha = _pad(rgb, margin), _pad(alpha, margin, clear=True)
        if face is not None:
            face = (face[0] + margin, face[1] + margin, face[2] + margin, face[3] + margin)
        if depth is not None:
            depth = np.pad(np.asarray(depth, dtype=np.float32), margin, mode="edge")
        full_mask = np.asarray(alpha) >= 128
    box = _bbox(full_mask, margin)
    crop_w, crop_h = box[2] - box[0], box[3] - box[1]
    scale = max_side / float(max(crop_w, crop_h))
    grid_w, grid_h = max(4, round(crop_w * scale)), max(4, round(crop_h * scale))

    alpha_crop = alpha.crop(box)
    coverage = np.asarray(alpha_crop.resize((grid_w, grid_h), Image.Resampling.BILINEAR),
                          dtype=np.float32) / 255
    mask = coverage >= 0.5

    # A pillow: rounded like a balloon near the outline, gently domed inside.
    # Front and back meet at a pinched seam (a round, vertical edge would need
    # far finer cells along the outline than the rest of the toy).
    dist = _fine_distance(alpha_crop, grid_w, grid_h)
    dist = _distance_inside(mask) if dist is None else dist * mask
    reach = max(1.0, float(dist.max()) * PUFF_REACH)
    t = np.minimum(dist, reach) / reach
    pillow = reach * (1 - (1 - t) ** 2) ** 0.75 + 0.4 * (dist - t * reach)
    # Smooth minimum with a straight rise from the seam, so the rise stays
    # gentle enough to resolve within a cell and is unchanged further in.
    seam = SEAM_SLOPE * dist
    pillow = np.minimum(pillow, seam) - np.log1p(np.exp(-np.abs(pillow - seam)))
    pillow = np.maximum(pillow, 0.0)
    pillow = _blur(pillow, max(0.6, reach * 0.08))
    # The blur carries the middle's height out to the outline, where it ended
    # in a wall about ten cells high: taper it to the seam again, by a
    # smoothed distance (the distance steps from cell to cell, and wrinkled it).
    seam = SEAM_SLOPE * _blur(dist, SEAM_BLUR) * mask
    pillow = np.minimum(pillow, seam) - np.log1p(np.exp(-np.abs(pillow - seam)))
    pillow = np.maximum(pillow, 0.0) * mask

    front = pillow.copy()
    if depth is not None and detail > 0:
        d_img = Image.fromarray(np.asarray(depth, dtype=np.float32)).crop(box)
        d = np.asarray(d_img.resize((grid_w, grid_h), Image.Resampling.BILINEAR), np.float32)
        inside = d[mask]
        lo, hi = np.percentile(inside, 5), np.percentile(inside, 95)
        d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        d = _blur(d, 0.8)
        broad = _blur(d, reach * 0.6)
        shape = 0.4 * (broad - 0.5) + 1.0 * (d - broad)  # mostly the local bumps
        fade = np.clip(dist / reach, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        front = pillow + detail * 0.45 * reach * shape * fade
        front = np.maximum(front, 0.25 * pillow)
        # The back mirrors the front's body shape (a belly, a rounder head,
        # limbs standing out) but not its small features (eyes, a snout).
        rounded = 0.4 * (broad - 0.5) + 1.0 * (_blur(d, reach * 0.25) - broad)
        back = pillow + BACK_SHAPE * detail * 0.45 * reach * rounded * fade
        back = np.maximum(back, 0.5 * pillow)
    else:
        back = pillow
    front = front * mask
    back = BACK_DEPTH * back * mask

    # Texture atlas: the front colours, and a softened copy for the guessed back.
    filled = fill_outside(rgb.crop(box), alpha_crop)
    tex_h = min(TEXTURE_MAX_SIDE, crop_h)
    tex_w = max(1, round(crop_w * tex_h / crop_h))
    front_tex = filled.resize((tex_w, tex_h), Image.Resampling.LANCZOS)
    # Blurred enough that faces and markings don't show through from behind.
    if face is not None:  # into the texture's pixels
        k = tex_h / float(crop_h)
        face = (round((face[0] - box[0]) * k), round((face[1] - box[1]) * k),
                round((face[2] - box[0]) * k), round((face[3] - box[1]) * k))
    back_tex = back_colours(front_tex, alpha_crop.resize((tex_w, tex_h), Image.Resampling.BILINEAR),
                            person=person, face=face)
    atlas = Image.new("RGB", (tex_w * 2, tex_h))
    atlas.paste(front_tex, (0, 0))
    atlas.paste(back_tex, (tex_w, 0))
    return ToyRelief(front=front.astype(np.float32), back=back.astype(np.float32),
                     mask=mask, atlas=atlas, coverage=coverage)


def relief_mesh(relief: ToyRelief) -> ReliefMesh:
    """A closed mesh: the front and back surfaces meet along the outline (where
    the vertices are doubled so each side keeps its own texture)."""
    m = relief.mask
    h, w = m.shape
    q = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    for _ in range(8):
        qp = np.pad(q, 1)
        touch = qp[:-1, :-1] | qp[:-1, 1:] | qp[1:, :-1] | qp[1:, 1:]
        inner = qp[:-1, :-1] & qp[:-1, 1:] & qp[1:, :-1] & qp[1:, 1:]
        # A cell with all four corners on the outline (a sliver one or two cells
        # thin) would pin the front onto the back: leave it out.
        sliver = q & ~(inner[:-1, :-1] | inner[:-1, 1:] | inner[1:, :-1] | inner[1:, 1:])
        if not sliver.any():
            break
        q = q & ~sliver
    if not q.any():
        raise ValueError("the toy is too thin to build a model from")

    iy, ix = np.nonzero(touch)
    n = len(iy)
    index = np.full((h, w), -1, dtype=np.int64)
    index[iy, ix] = np.arange(n)

    gx = ix.astype(np.float64)
    gy = iy.astype(np.float64)
    if relief.coverage is not None:
        # Slide the outline's vertices onto the soft edge, off the pixel staircase.
        cov = _blur(relief.coverage, 0.7)
        grad_y, grad_x = np.gradient(cov)
        rim = ~inner[iy, ix]
        ry, rx = iy[rim], ix[rim]
        g = np.stack([grad_x[ry, rx], grad_y[ry, rx]], 1)
        g_len = np.linalg.norm(g, axis=1)
        step = np.clip((0.5 - cov[ry, rx]) / np.maximum(g_len, 1e-3), -0.9, 0.9)
        step = np.where(g_len > 1e-3, step, 0.0)
        gx[rim] += step * g[:, 0] / np.maximum(g_len, 1e-3)
        gy[rim] += step * g[:, 1] / np.maximum(g_len, 1e-3)
    x = (gx - (w - 1) / 2.0) / h
    y = ((h - 1) / 2.0 - gy) / h
    front_h, back_h = relief.front, relief.back
    if EDGE_RELAX_ROUNDS > 0:
        # The heights rise steeply from the outline, over its pixel steps, and
        # rippled across it there: even them out with their neighbours, a few
        # cells in (the outline itself stays put).
        front_h = _relax_near_rim(front_h, inner, touch)
        back_h = _relax_near_rim(back_h, inner, touch)
    z_front = (np.where(inner[iy, ix], front_h[iy, ix], 0.0) + EDGE_HALF) / h
    z_back = -(np.where(inner[iy, ix], back_h[iy, ix], 0.0) + EDGE_HALF) / h
    positions = np.concatenate([
        np.stack([x, y, z_front], axis=1),
        np.stack([x, y, z_back], axis=1),
    ]).astype(np.float32)
    # Sample the colour where the vertex now sits (the outline is slid to
    # smooth its steps), not at its grid cell, so the seam isn't ticked.
    # The result's outline is drawn darker (its edge shading and seams): on
    # the model the side band would stretch that into a dark line. The
    # outermost cells take their colours from a little further in instead.
    ring_dist = np.where(touch, float(EDGE_COLOUR_SPAN), -1.0)  # rising inwards, also from outside
    front_cells = (touch & ~inner).copy()
    for d in range(EDGE_COLOUR_SPAN):
        ring_dist[front_cells & (ring_dist == EDGE_COLOUR_SPAN)] = d
        p = np.pad(front_cells, 1)
        front_cells = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & touch
    in_y, in_x = np.gradient(_blur(ring_dist, 1.5))
    in_len = np.maximum(np.hypot(in_x, in_y), 1e-6)
    shift = EDGE_COLOUR_INSET * np.clip(1 - ring_dist[iy, ix] / EDGE_COLOUR_SPAN, 0, 1)
    sx = gx + shift * in_x[iy, ix] / in_len[iy, ix]
    sy = gy + shift * in_y[iy, ix] / in_len[iy, ix]
    u = (np.clip(sx, 0, w - 1) + 0.5) / w * 0.5
    v = (np.clip(sy, 0, h - 1) + 0.5) / h
    uvs = np.concatenate([np.stack([u, v], 1), np.stack([u + 0.5, v], 1)]).astype(np.float32)

    qy, qx = np.nonzero(q)
    a, b = index[qy, qx], index[qy, qx + 1]
    c, d = index[qy + 1, qx], index[qy + 1, qx + 1]
    front_quads = np.stack([a, b, c, d], axis=1)
    back_quads = front_quads + n
    quads = np.concatenate([front_quads, back_quads])
    # Split each quad along a diagonal that doesn't join two outline vertices:
    # such a diagonal would pin the front onto the back along a line.
    rim = ~inner
    rim_a, rim_b = rim[qy, qx], rim[qy, qx + 1]
    rim_c, rim_d = rim[qy + 1, qx], rim[qy + 1, qx + 1]
    across_bc = (~(rim_b & rim_c) | (rim_a & rim_d))[:, None]
    fa, fb, fc, fd = front_quads.T
    ba, bb, bc, bd = back_quads.T
    front_1 = np.where(across_bc, np.stack([fa, fc, fb], 1), np.stack([fa, fd, fb], 1))
    front_2 = np.where(across_bc, np.stack([fb, fc, fd], 1), np.stack([fa, fc, fd], 1))
    back_1 = np.where(across_bc, np.stack([ba, bb, bc], 1), np.stack([ba, bb, bd], 1))
    back_2 = np.where(across_bc, np.stack([bb, bd, bc], 1), np.stack([ba, bd, bc], 1))
    front_tris = np.concatenate([front_1, front_2])
    band = _edge_band(positions, uvs, front_tris, n, h)
    positions = np.concatenate([positions, band[0]]).astype(np.float32)
    uvs = np.concatenate([uvs, band[1]]).astype(np.float32)
    quads = np.concatenate([quads, band[2]])
    triangles = np.concatenate([front_tris, back_1, back_2, band[3]]).astype(np.uint32)  # outwards
    normals = vertex_normals(positions, triangles)
    # The band's curve is known: its own normals are smooth along the outline,
    # where the triangles' tilt with every step of it.
    normals[band[4]] = band[5]
    # Near the outline the surface rises steeply over the outline's steps, and
    # each step tilted its triangles and showed as a dash: smooth the shading
    # there with its neighbours, leading into the band's.
    rim_cells = touch & ~inner
    near = rim_cells.copy()
    for _ in range(EDGE_SOFTEN):
        p = np.pad(near, 1)
        near = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & touch
    near_v = np.concatenate([near[iy, ix], near[iy, ix], np.zeros(len(positions) - 2 * n, bool)])
    near_v[band[4]] = False  # the band's own are exact
    normals = _soften(normals, triangles, near_v, EDGE_SOFTEN_ROUNDS)
    return ReliefMesh(positions=positions, uvs=uvs, quads=quads,
                      triangles=triangles, atlas=relief.atlas, normals=normals)


def _relax_near_rim(height: np.ndarray, inner: np.ndarray, touch: np.ndarray) -> np.ndarray:
    """height, averaged with its neighbours over the inner cells within
    EDGE_RELAX cells of the outline (rim cells keep their own)."""
    rim = touch & ~inner
    near = rim.copy()
    for _ in range(EDGE_RELAX):
        p = np.pad(near, 1)
        near = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & touch
    which = near & inner
    if not which.any():
        return height
    hgt = np.where(inner, height, 0.0).astype(np.float64)
    weight = inner.astype(np.float64)
    for _ in range(EDGE_RELAX_ROUNDS):
        hp, wp = np.pad(hgt * weight, 1), np.pad(weight, 1)
        total = (hp[1:-1, 1:-1] + hp[:-2, 1:-1] + hp[2:, 1:-1] + hp[1:-1, :-2] + hp[1:-1, 2:]
                 + hp[:-2, :-2] + hp[:-2, 2:] + hp[2:, :-2] + hp[2:, 2:])
        count = (wp[1:-1, 1:-1] + wp[:-2, 1:-1] + wp[2:, 1:-1] + wp[1:-1, :-2] + wp[1:-1, 2:]
                 + wp[:-2, :-2] + wp[:-2, 2:] + wp[2:, :-2] + wp[2:, 2:])
        hgt = np.where(which, total / np.maximum(count, 1.0), hgt)
    return np.where(inner, hgt, height)


def _soften(normals: np.ndarray, triangles: np.ndarray, which: np.ndarray, rounds: int) -> np.ndarray:
    """normals, with those in `which` averaged with their neighbours'."""
    if rounds <= 0 or not which.any():
        return normals
    t = triangles.astype(np.int64)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    edges = edges[which[edges[:, 0]] | which[edges[:, 1]]]
    unit = normals.astype(np.float64)
    for _ in range(rounds):
        total = unit.copy()
        np.add.at(total, edges[:, 0], unit[edges[:, 1]])
        np.add.at(total, edges[:, 1], unit[edges[:, 0]])
        total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
        unit = np.where(which[:, None], total, unit)
    return unit.astype(np.float32)


def _edge_band(positions: np.ndarray, uvs: np.ndarray, front_tris: np.ndarray, n: int, h: int):
    """The rounded band round the toy's side, from the front's outline (vertex
    i) to the back's (vertex i + n). Its curve leaves the front at about the
    front's own slope, bulges a little outwards and meets the back the same
    way. Returns its new vertices' positions and uvs, and its quads and
    triangles (indices continuing after the 2n surface vertices)."""
    tri = front_tris.astype(np.int64)
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    outline = directed[count[inverse.ravel()] == 1]  # a→b with the front on its left
    rim = np.unique(outline)
    slot = np.full(n, -1, dtype=np.int64)
    slot[rim] = np.arange(len(rim))

    # Outwards from each outline vertex: to the right of its edges, smoothed
    # along the outline so the band doesn't zig-zag with its steps.
    step = positions[outline[:, 1], :2].astype(np.float64) - positions[outline[:, 0], :2]
    right = np.stack([step[:, 1], -step[:, 0]], 1)
    out = np.zeros((len(rim), 2))
    np.add.at(out, slot[outline[:, 0]], right)
    np.add.at(out, slot[outline[:, 1]], right)
    for _ in range(4):
        smooth = out.copy()
        np.add.at(smooth, slot[outline[:, 0]], out[slot[outline[:, 1]]])
        np.add.at(smooth, slot[outline[:, 1]], out[slot[outline[:, 0]]])
        out = smooth / np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)

    # The curve: θ from start to 180 - start round an ellipse whose ends sit on
    # the front and back outlines and whose slope there matches the seam's rise.
    start = math.radians(EDGE_START)
    tall = EDGE_HALF / math.cos(start)
    wide = tall * math.tan(start) / SEAM_SLOPE
    rings = EDGE_RINGS
    half = rings // 2
    base = positions[rim].astype(np.float64)
    m = len(rim)
    new_p, new_uv, ring_ids = [], [], {}
    count_v = 2 * n

    def normal_at(theta: float) -> np.ndarray:
        nz = wide * math.cos(theta)
        ns = tall * math.sin(theta)
        v = np.concatenate([out * ns, np.full((m, 1), nz)], 1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    known_i = [rim, rim + n]
    known_n = [normal_at(start), normal_at(math.pi - start)]
    for k in range(1, rings):
        theta = start + (math.pi - 2 * start) * k / rings
        reach = wide * (math.sin(theta) - math.sin(start)) / h
        p = np.empty((m, 3))
        p[:, :2] = base[:, :2] + out * reach
        p[:, 2] = tall * math.cos(theta) / h
        sides = ("front", "back") if k == half else (("front",) if k < half else ("back",))
        for side in sides:  # the middle row twice: the front's colours, then the back's
            uv = uvs[rim] + (0.5 if side == "back" else 0.0) * np.array([1.0, 0.0])
            new_p.append(p)
            new_uv.append(uv)
            ring_ids[(k, side)] = count_v + np.arange(m)
            known_i.append(ring_ids[(k, side)])
            known_n.append(normal_at(theta))
            count_v += m

    def ring(k: int, side: str) -> np.ndarray:  # vertex index for each outline slot
        if k == 0:
            return rim
        if k == rings:
            return rim + n
        return ring_ids.get((k, side), ring_ids.get((k, "front" if k < half else "back")))

    a_slot, b_slot = slot[outline[:, 0]], slot[outline[:, 1]]
    quads, tris = [], []
    for k in range(rings):
        side = "front" if k < half else "back"
        lo, hi = ring(k, side), ring(k + 1, side)
        a0, b0, a1, b1 = lo[a_slot], lo[b_slot], hi[a_slot], hi[b_slot]
        quads.append(np.stack([a0, b0, a1, b1], 1))
        tris.append(np.stack([b0, a0, a1], 1))
        tris.append(np.stack([b0, a1, b1], 1))
    return (np.concatenate(new_p), np.concatenate(new_uv),
            np.concatenate(quads), np.concatenate(tris),
            np.concatenate(known_i), np.concatenate(known_n).astype(np.float32))


def vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Smooth normals. Vertices at the same place (the doubled outline) mostly
    share one, so the seam is shaded round instead of jagged."""
    key = np.round(positions.astype(np.float64) * 1e6).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    p0, p1, p2 = (positions[triangles[:, k]].astype(np.float64) for k in range(3))
    face = np.cross(p1 - p0, p2 - p0)  # length is twice the area: area-weighted
    welded = np.zeros((weld.max() + 1, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(welded, weld[triangles[:, k]], face)
    welded = _smooth_seam(welded, weld, triangles)
    normals = welded[weld]
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-12, normals / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])
    return normals.astype(np.float32)


def _smooth_seam(welded: np.ndarray, weld: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """welded (one normal per position) averaged along the seam with its
    neighbours there. The outline steps from cell to cell, and the steep
    triangles beside it tilt one way, then the other: each step caught the
    light on its own, a striped line down the toy's side."""
    count = np.bincount(weld, minlength=len(welded))
    seam = count >= 2  # the doubled outline: front and back vertices in one place
    if not seam.any():
        return welded
    unit = welded / np.maximum(np.linalg.norm(welded, axis=1, keepdims=True), 1e-12)
    groups = weld[triangles]  # each corner's position
    edges = np.concatenate([groups[:, [0, 1]], groups[:, [1, 2]], groups[:, [2, 0]]])
    edges = edges[seam[edges[:, 0]] & seam[edges[:, 1]] & (edges[:, 0] != edges[:, 1])]
    if not len(edges):
        return welded
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    for _ in range(SEAM_SMOOTHING):
        total = unit.copy()  # itself, plus each neighbour along the seam
        np.add.at(total, edges[:, 0], unit[edges[:, 1]])
        np.add.at(total, edges[:, 1], unit[edges[:, 0]])
        total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
        unit = np.where(seam[:, None], total, unit)
    return unit


# ---------------------------------------------------------------- files

def glb_bytes(mesh: ReliefMesh, height_m: float = GLB_HEIGHT_M) -> bytes:
    """A binary glTF 2.0 file: the mesh standing on the ground, textured."""
    pos = mesh.positions.astype(np.float64) * height_m
    pos[:, 1] -= pos[:, 1].min()
    pos = pos.astype(np.float32)
    normals = mesh_normals(mesh)
    uvs = mesh.uvs.astype(np.float32)
    indices = mesh.triangles.astype(np.uint32).ravel()
    png = io.BytesIO()
    mesh.atlas.save(png, format="PNG", optimize=True)

    blobs = [pos.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), png.getvalue()]
    views, offset, binary = [], 0, bytearray()
    for i, blob in enumerate(blobs):
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(blob)}
        if i < 3:
            view["target"] = 34962  # ARRAY_BUFFER
        elif i == 3:
            view["target"] = 34963  # ELEMENT_ARRAY_BUFFER
        views.append(view)
        binary += blob
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)

    count = len(pos)
    doc = {
        "asset": {"version": "2.0", "generator": "Vinyl-Morph"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Pooltoy"}],
        "meshes": [{"name": "Pooltoy", "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0, "mode": 4,
        }]}],
        "materials": [{
            "name": "Vinyl",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                     "metallicFactor": 0.0, "roughnessFactor": 0.25},
        }],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3",
             "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": count, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": count, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(indices.size), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + bytes(binary))


def stl_bytes(mesh: ReliefMesh, height_mm: float = STL_HEIGHT_MM) -> bytes:
    """A binary STL in millimetres, lying on its back with the face up (z)."""
    pos = mesh.positions.astype(np.float64) * height_mm
    pos[:, 2] -= pos[:, 2].min()
    pos[:, :2] -= (pos[:, :2].min(axis=0) + pos[:, :2].max(axis=0)) / 2
    tri = mesh.triangles
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    normal = np.cross(p1 - p0, p2 - p0)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(tri), dtype=record)
    data["n"] = normal
    data["v"] = np.stack([p0, p1, p2], axis=1)
    header = b"Vinyl-Morph pooltoy relief".ljust(80, b" ")
    return header + struct.pack("<I", len(tri)) + data.tobytes()


def _usd_tuples(rows: np.ndarray) -> str:
    return ", ".join("(" + ", ".join(f"{v:.6g}" for v in row) + ")" for row in rows.tolist())


def usdz_bytes(mesh: ReliefMesh, height_m: float = GLB_HEIGHT_M) -> bytes:
    """A USDZ file (what iPhones and iPads open in AR Quick Look): the mesh
    standing on the ground, textured, as a text USD layer and a PNG."""
    pos = mesh.positions.astype(np.float64) * height_m
    pos[:, 1] -= pos[:, 1].min()
    normals = mesh_normals(mesh)
    st = np.stack([mesh.uvs[:, 0], 1.0 - mesh.uvs[:, 1]], axis=1)  # USD's origin is bottom-left
    tri = mesh.triangles
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    png = io.BytesIO()
    mesh.atlas.save(png, format="PNG", optimize=True)
    material = "/Root/Materials/Vinyl"
    usda = f"""#usda 1.0
(
    customLayerData = {{
        string creator = "Vinyl-Morph"
    }}
    defaultPrim = "Root"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Root" (
    kind = "component"
)
{{
    def Mesh "Pooltoy" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        float3[] extent = [{_usd_tuples(np.stack([lo, hi]))}]
        int[] faceVertexCounts = [{", ".join(["3"] * len(tri))}]
        int[] faceVertexIndices = [{", ".join(map(str, tri.ravel().tolist()))}]
        rel material:binding = <{material}>
        normal3f[] normals = [{_usd_tuples(normals)}] (
            interpolation = "vertex"
        )
        point3f[] points = [{_usd_tuples(pos)}]
        texCoord2f[] primvars:st = [{_usd_tuples(st)}] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}

    def Scope "Materials"
    {{
        def Material "Vinyl"
        {{
            token outputs:surface.connect = <{material}/Surface.outputs:surface>

            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = <{material}/Texture.outputs:rgb>
                float inputs:metallic = 0
                float inputs:roughness = 0.25
                token outputs:surface
            }}

            def Shader "St"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}

            def Shader "Texture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/vinyl.png@
                float2 inputs:st.connect = <{material}/St.outputs:result>
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                token inputs:sourceColorSpace = "sRGB"
                float3 outputs:rgb
            }}
        }}
    }}
}}
"""
    return _aligned_zip([("model.usda", usda.encode("utf-8")),
                         ("textures/vinyl.png", png.getvalue())])


def _aligned_zip(files: List[Tuple[str, bytes]]) -> bytes:
    """An uncompressed zip whose file contents start on 64-byte boundaries, as
    USDZ requires (padding goes in each local header's extra field)."""
    out, central = bytearray(), bytearray()
    dos_date = (1 << 5) | 1  # 1980-01-01
    for name, data in files:
        raw = name.encode("utf-8")
        crc = zlib.crc32(data) & 0xFFFFFFFF
        offset = len(out)
        pad = -(offset + 30 + len(raw) + 4) % 64
        extra = struct.pack("<HH", 0x1986, pad) + b"\0" * pad
        out += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, dos_date, crc,
                           len(data), len(data), len(raw), len(extra)) + raw + extra
        out += data
        central += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 0, 0, dos_date,
                               crc, len(data), len(data), len(raw), 0, 0, 0, 0, 0, offset) + raw
    start = len(out)
    out += central
    out += struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(files), len(files), len(central),
                       start, 0)
    return bytes(out)


MODEL_FORMATS = {".glb": glb_bytes, ".stl": stl_bytes, ".usdz": usdz_bytes}


def save_model(mesh: ReliefMesh, path: str) -> None:
    """Saves as STL or USDZ by the name's ending, else as GLB."""
    ext = os.path.splitext(path)[1].lower()
    data = MODEL_FORMATS.get(ext, glb_bytes)(mesh)
    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------- rendering

class TurntableRenderer:
    """Draws the mesh from any angle by splatting points dense enough to leave
    no gaps, shaded like glossy vinyl. Sample sets are cached per picture size."""

    def __init__(self, mesh: ReliefMesh, gloss: float = 0.6):
        self.mesh = mesh
        self.gloss = gloss
        pos = mesh.positions.astype(np.float32)
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        self._centre = (lo + hi) / 2
        self._radius = float(np.linalg.norm(pos - self._centre, axis=1).max())
        self._normals = mesh_normals(mesh)
        self._atlas = np.asarray(mesh.atlas.convert("RGB"), dtype=np.float32)
        self._samples: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _scale(self, size: int) -> float:
        return 0.46 * size / self._radius  # pixels per model unit; fits every angle

    def _colours(self, uv: np.ndarray) -> np.ndarray:
        h, w = self._atlas.shape[:2]
        x = np.clip(uv[:, 0] * w - 0.5, 0, w - 1.001)
        y = np.clip(uv[:, 1] * h - 0.5, 0, h - 1.001)
        x0, y0 = x.astype(np.int64), y.astype(np.int64)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        a = self._atlas
        top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
        bottom = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
        return (top * (1 - fy) + bottom * fy).astype(np.float32)

    def _sample(self, size: int):
        if size in self._samples:
            return self._samples[size]
        spacing = 0.8 / self._scale(size)  # model units between points: under a pixel
        mesh = self.mesh
        pos, nrm, uv = mesh.positions, self._normals, mesh.uvs
        a, b, c, d = (mesh.quads[:, k] for k in range(4))
        edge = np.max(np.stack([
            np.linalg.norm(pos[a] - pos[b], axis=1), np.linalg.norm(pos[c] - pos[d], axis=1),
            np.linalg.norm(pos[a] - pos[c], axis=1), np.linalg.norm(pos[b] - pos[d], axis=1),
        ]), axis=0)
        splits = np.clip(np.ceil(edge / spacing), 1, 24).astype(np.int64)
        out_p, out_n, out_uv = [], [], []
        for k in np.unique(splits):
            sel = np.nonzero(splits == k)[0]
            t = (np.arange(k, dtype=np.float32) + 0.5) / k
            uu, vv = (g.ravel() for g in np.meshgrid(t, t))
            weights = np.stack([(1 - uu) * (1 - vv), uu * (1 - vv), (1 - uu) * vv, uu * vv])
            corners = [mesh.quads[sel, j] for j in range(4)]
            for src, dst in ((pos, out_p), (nrm, out_n), (uv, out_uv)):
                acc = sum(weights[j][None, :, None] * src[corners[j]][:, None, :]
                          for j in range(4))
                dst.append(acc.reshape(-1, src.shape[1]).astype(np.float32))
        p = np.concatenate(out_p) - self._centre
        n = np.concatenate(out_n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        colours = self._colours(np.concatenate(out_uv))
        while len(self._samples) >= 2:  # e.g. the preview and a full-size photo
            self._samples.pop(next(iter(self._samples)))
        self._samples[size] = (p, n, colours)
        return self._samples[size]

    def render(self, angle: float, size: int = 720, tilt: float = 10.0,
               supersample: int = 2) -> Image.Image:
        """The toy turned `angle` degrees about its vertical axis (0 faces the
        camera) and seen from `tilt` degrees above, on a transparent square."""
        big = size * supersample
        p, n, colours = self._sample(big)
        yaw, pitch = math.radians(angle), math.radians(tilt)
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        rot = (np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
               @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32))
        pr = p @ rot.T
        nr = n @ rot.T

        scale = self._scale(big)
        px = np.round(big / 2 + pr[:, 0] * scale).astype(np.int64)
        py = np.round(big / 2 - pr[:, 1] * scale).astype(np.int64)
        ok = (px >= 0) & (px < big) & (py >= 0) & (py < big)
        # Points facing away are hidden on a closed toy, but where the nearer
        # side's points are sparse they won the depth test and showed through
        # as dashes; a little slack keeps the outline whole.
        ok &= nr[:, 2] > -BACKFACE_SLACK
        px, py, depth = px[ok], py[ok], pr[ok, 2]
        pix = py * big + px
        nearest = np.full(big * big, -np.inf, dtype=np.float32)
        np.maximum.at(nearest, pix, depth)
        win = depth >= nearest[pix]
        pix_w = pix[win]
        sel = np.nonzero(ok)[0][win]

        shade = self._shade(colours[sel], nr[sel])
        rgb = np.zeros((big * big, 3), np.float32)
        cover = np.zeros(big * big, np.float32)
        rgb[pix_w] = shade
        cover[pix_w] = 1.0
        rgb, cover = rgb.reshape(big, big, 3), cover.reshape(big, big)
        rgb, cover = self._fill_pinholes(rgb, cover)

        rgba = np.dstack([rgb, cover * 255]).clip(0, 255).astype(np.uint8)
        image = Image.fromarray(rgba, "RGBA")
        if supersample > 1:
            image = _premultiplied_resize(image, size)
        return image

    def _shade(self, colour: np.ndarray, normal: np.ndarray) -> np.ndarray:
        key = np.array([-0.45, 0.6, 0.66], np.float32)
        key /= np.linalg.norm(key)
        fill = np.array([0.7, 0.1, 0.7], np.float32)
        fill /= np.linalg.norm(fill)
        half = key + np.array([0, 0, 1], np.float32)
        half /= np.linalg.norm(half)
        n_key = np.clip(normal @ key, 0, 1)
        n_fill = np.clip(normal @ fill, 0, 1)
        rim = np.clip(1 - np.abs(normal[:, 2]), 0, 1) ** 3
        # The result's colours already hold its own highlights: light gently.
        light = 0.62 + 0.3 * n_key + 0.12 * n_fill
        spec = np.clip(normal @ half, 0, 1) ** 48 * (90 + 160 * self.gloss)
        return colour * light[:, None] + (spec + 40 * rim)[:, None]

    @staticmethod
    def _fill_pinholes(rgb: np.ndarray, cover: np.ndarray):
        """Fills single missing pixels whose opposite neighbours are both drawn."""
        pad_c = np.pad(cover, 1)
        pad_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)))
        left, right = pad_c[1:-1, :-2], pad_c[1:-1, 2:]
        up, down = pad_c[:-2, 1:-1], pad_c[2:, 1:-1]
        horiz = (cover == 0) & (left > 0) & (right > 0)
        vert = (cover == 0) & (up > 0) & (down > 0) & ~horiz
        avg_h = (pad_rgb[1:-1, :-2] + pad_rgb[1:-1, 2:]) / 2
        avg_v = (pad_rgb[:-2, 1:-1] + pad_rgb[2:, 1:-1]) / 2
        rgb = rgb.copy()
        rgb[horiz] = avg_h[horiz]
        rgb[vert] = avg_v[vert]
        cover = np.where(horiz | vert, 1.0, cover)
        return rgb, cover


def _premultiplied_resize(image: Image.Image, size: int) -> Image.Image:
    """Shrinks an RGBA image without dark fringes along transparent edges."""
    arr = np.asarray(image, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255
    pre = Image.fromarray(np.dstack([arr[:, :, :3] * alpha, arr[:, :, 3:]]).astype(np.uint8), "RGBA")
    small = np.asarray(pre.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
    a = small[:, :, 3:4] / 255
    rgb = np.where(a > 1e-3, small[:, :, :3] / np.maximum(a, 1e-3), 0)
    return Image.fromarray(np.dstack([rgb, small[:, :, 3:]]).clip(0, 255).astype(np.uint8), "RGBA")


def on_background(frame: Image.Image, colour=VIDEO_BACKGROUND) -> Image.Image:
    """A render over a soft studio gradient, as an RGB picture."""
    w, h = frame.size
    ramp = np.linspace(1.18, 0.82, h, dtype=np.float32)[:, None, None]
    base = np.ones((h, w, 3), np.float32) * np.array(colour, np.float32) * ramp
    bg = Image.fromarray(base.clip(0, 255).astype(np.uint8), "RGB")
    bg.paste(frame, (0, 0), frame)
    return bg


def turntable_angles(motion: str, frames: int) -> List[float]:
    if motion == MOTION_SWAY:
        return [SWAY_DEGREES * math.sin(2 * math.pi * k / frames) for k in range(frames)]
    return [360.0 * k / frames for k in range(frames)]


def ffmpeg_path() -> Optional[str]:
    return shutil.which("ffmpeg")


def write_turntable(
    renderer: TurntableRenderer,
    path: str,
    motion: str = MOTION_SPIN,
    size: int = 640,
    seconds: float = 4.0,
    fps: int = 24,
    tilt: float = 10.0,
    progress: Optional[Callable[[int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> int:
    """Writes a looping turntable video. MP4 and WebM go through ffmpeg; GIF
    and WebP are written directly. Returns the number of frames, or 0 if
    `cancelled` said stop (and nothing is left behind)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        raise VideoError(f"Save the video as {', '.join(VIDEO_EXTENSIONS)}")
    size -= size % 2  # H.264 needs even sizes
    if ext == ".gif":
        size = min(size, 480)
        fps = min(fps, 20)
    total = max(2, int(round(seconds * fps)))
    angles = turntable_angles(motion, total)

    def frames():
        for k, angle in enumerate(angles):
            if cancelled and cancelled():
                return
            frame = on_background(renderer.render(angle, size=size, tilt=tilt))
            yield frame
            if progress:
                progress(k + 1, total)

    if ext in FFMPEG_EXTENSIONS:
        return _encode_ffmpeg(frames(), path, size, fps, total, ext)
    pictures = list(frames())
    if len(pictures) < total:
        return 0
    duration = int(round(1000 / fps))
    if ext == ".gif":
        palette = pictures[len(pictures) // 4].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        paletted = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
        paletted[0].save(path, save_all=True, append_images=paletted[1:],
                         duration=duration, loop=0, disposal=1)
    else:
        pictures[0].save(path, save_all=True, append_images=pictures[1:],
                         duration=duration, loop=0, quality=88, method=4)
    return total


_ENCODERS: Dict[str, frozenset] = {}

# Best first. H.264 isn't in every ffmpeg (the Flatpak runtime has it only with
# its codecs-extra add-on); MPEG-4 part 2 is built into all of them.
VIDEO_CODECS = {
    ".mp4": [
        ("libx264", ["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium"]),
        ("libopenh264", ["-pix_fmt", "yuv420p", "-b:v", "4M"]),
        ("mpeg4", ["-pix_fmt", "yuv420p", "-q:v", "2"]),
    ],
    ".webm": [
        ("libvpx-vp9", ["-pix_fmt", "yuv420p", "-crf", "30", "-b:v", "0"]),
        ("libvpx", ["-pix_fmt", "yuv420p", "-crf", "8", "-b:v", "4M"]),
    ],
}


def ffmpeg_encoders(exe: str) -> frozenset:
    """The names of the video encoders this ffmpeg has (cached)."""
    if exe not in _ENCODERS:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True,
                                 text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        names = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith("V") and len(parts[0]) == 6:
                names.add(parts[1])
        _ENCODERS[exe] = frozenset(names)
    return _ENCODERS[exe]


def video_codec_args(ext: str, encoders: frozenset) -> Optional[List[str]]:
    """ffmpeg arguments for the best encoder available for `ext`, or None."""
    for name, args in VIDEO_CODECS.get(ext, []):
        if name in encoders:
            extra = ["-movflags", "+faststart"] if ext == ".mp4" else []
            return ["-c:v", name] + args + extra
    return None


def _encode_ffmpeg(frames, path: str, size: int, fps: int, total: int, ext: str) -> int:
    exe = ffmpeg_path()
    if exe is None:
        raise VideoError("MP4 and WebM videos need ffmpeg installed. "
                         "Save as .webp or .gif instead, or install ffmpeg.")
    codec = video_codec_args(ext, ffmpeg_encoders(exe))
    if codec is None:
        raise VideoError(f"This ffmpeg can't write {ext[1:].upper()} videos. "
                         "Save as .webp or .gif instead.")
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size}x{size}", "-r", str(fps), "-i", "-"] + codec + [path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    written = 0
    try:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
            written += 1
    except BrokenPipeError:
        pass
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace").strip()
    code = proc.wait()
    if written < total:
        _remove(path)
        if code != 0 and err:
            raise VideoError(f"ffmpeg failed: {err.splitlines()[-1]}")
        return 0
    if code != 0:
        _remove(path)
        raise VideoError(f"ffmpeg failed: {err.splitlines()[-1] if err else f'exit {code}'}")
    return total


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
