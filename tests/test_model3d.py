"""Checks of the 3D relief models: their shape, the GLB and STL files, renders
and turntable videos. numpy and PIL only; no models are loaded."""
import io
import json
import struct

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")

import model3d  # noqa: E402


def disk_toy(size=128, depth=True):
    """An orange disk with dark eyes on the studio background, its cut-out, and a
    depth estimate bulging in the middle."""
    rgb = Image.new("RGB", (size, size), model3d.VIDEO_BACKGROUND)
    alpha = Image.new("L", (size, size), 0)
    box = (size // 8, size // 8, size * 7 // 8, size * 7 // 8)
    ImageDraw.Draw(rgb).ellipse(box, fill=(230, 120, 40))
    ImageDraw.Draw(alpha).ellipse(box, fill=255)
    for cx in (0.4, 0.6):
        r = max(2, size // 50)  # eyes about as big as on a real toy picture
        x, y = int(size * cx), int(size * 0.4)
        ImageDraw.Draw(rgb).ellipse((x - r, y - r, x + r, y + r), fill=(20, 20, 20))
    if not depth:
        return rgb, alpha, None
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.exp(-((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (2 * (size / 5) ** 2))
    return rgb, alpha, d.astype(np.float32)


@pytest.fixture(scope="module")
def mesh():
    return model3d.relief_mesh(model3d.build_relief(*disk_toy(), max_side=64))


def welded_edges(mesh):
    key = np.round(mesh.positions.astype(np.float64) * 1e6).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    tri = weld.ravel()[mesh.triangles.astype(np.int64)]
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)[1]


def test_relief_is_puffy_in_front_and_behind():
    relief = model3d.build_relief(*disk_toy(), max_side=64)
    m = relief.mask
    assert m.any() and not m[0].any() and not m[:, 0].any()  # the margin is empty
    assert (relief.front[m] >= 0).all() and (relief.back[m] >= 0).all()
    assert (relief.front[~m] == 0).all() and (relief.back[~m] == 0).all()
    h, w = m.shape
    centre, edge = relief.front[h // 2, w // 2], relief.front[m].min()
    assert centre > 4 * max(edge, 0.1)  # rises from the seam to a dome
    assert relief.back[h // 2, w // 2] > 0.3 * centre
    # The atlas holds the front colours, then a softened copy for the back.
    aw = relief.atlas.width // 2
    assert relief.atlas.width == 2 * aw


def test_back_follows_the_body_but_not_small_features():
    size = 128
    rgb, alpha, _ = disk_toy(size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    belly = np.exp(-((xx - 64) ** 2 + (yy - 80) ** 2) / (2 * 18.0 ** 2))   # a big bulge low down
    nose = np.exp(-((xx - 64) ** 2 + (yy - 50) ** 2) / (2 * 2.0 ** 2))     # a small snout
    plain = model3d.build_relief(rgb, alpha, None, max_side=64)
    shaped = model3d.build_relief(rgb, alpha, belly + nose, max_side=64)
    # Grid rows of the belly and the snout (the grid covers the disk plus a margin).
    h, w = shaped.mask.shape
    row = lambda y: int(round((y - 16 + 2) / (96 + 4) * h))  # noqa: E731
    belly_gain = shaped.back[row(80), w // 2] / plain.back[row(80), w // 2]
    nose_front = shaped.front[row(50), w // 2] - shaped.front[row(46), w // 2]
    nose_back = shaped.back[row(50), w // 2] - shaped.back[row(46), w // 2]
    assert belly_gain > 1.05                     # the back is fuller behind the belly
    assert nose_front > 0.5                      # the snout stands out in front
    assert abs(nose_back) < 0.25 * nose_front    # but not behind


def test_a_toy_cut_off_by_the_picture_edge_closes_round():
    # A disk whose bottom third is outside the picture, like a close-up's shoulders.
    size = 128
    rgb = Image.new("RGB", (size, size), model3d.VIDEO_BACKGROUND)
    alpha = Image.new("L", (size, size), 0)
    box = (16, 40, 112, 168)
    ImageDraw.Draw(rgb).ellipse(box, fill=(230, 120, 40))
    ImageDraw.Draw(alpha).ellipse(box, fill=255)
    relief = model3d.build_relief(rgb, alpha, None, max_side=64)
    m = relief.mask
    assert not m[-1].any()                      # a clear row below the cut
    rows = np.nonzero(m.any(axis=1))[0]
    cut, peak = relief.front[rows[-1]][m[rows[-1]]].max(), relief.front[m].max()
    assert cut < 0.35 * peak                    # it tapers to the seam, not a wall
    mesh = model3d.relief_mesh(relief)
    edges = welded_edges(mesh)
    assert (edges == 2).all()                   # still closed


def test_back_takes_the_body_colour_from_the_sides():
    # An orange toy with a big white chest: the chest is too big to be painted
    # over as a small feature, but it's in the middle, so the back is orange.
    size = 128
    rgb = Image.new("RGB", (size, size), model3d.VIDEO_BACKGROUND)
    alpha = Image.new("L", (size, size), 0)
    box = (16, 16, 112, 112)
    ImageDraw.Draw(rgb).ellipse(box, fill=(230, 120, 40))
    ImageDraw.Draw(rgb).ellipse((40, 40, 88, 88), fill=(245, 245, 240))
    ImageDraw.Draw(alpha).ellipse(box, fill=255)
    relief = model3d.build_relief(rgb, alpha, None, max_side=64)
    atlas = np.asarray(relief.atlas, dtype=np.float32)
    aw = atlas.shape[1] // 2
    h = atlas.shape[0]
    front_mid = atlas[h // 2, aw // 2]
    back_mid = atlas[h // 2, aw + aw // 2]
    assert front_mid[2] > 200                         # white in front
    assert abs(back_mid - (230, 120, 40)).max() < 30  # orange behind
    # Without the outline it can only keep the main colour areas.
    flat = np.asarray(model3d.back_colours(rgb), dtype=np.float32)
    assert flat[64, 64, 2] > 200


def test_back_hides_the_face():
    relief = model3d.build_relief(*disk_toy(), max_side=64)
    brightness = np.asarray(relief.atlas, dtype=np.float32).mean(axis=2)
    aw = brightness.shape[1] // 2
    front, back = brightness[:, :aw], brightness[:, aw:]
    body = (230 + 120 + 40) / 3
    assert front.min() < 0.5 * body   # the eyes are on the front
    assert back.min() > 0.8 * body    # but blurred away on the back


def test_the_seam_is_shaded_smoothly_along_its_length(monkeypatch):
    # The outline steps from cell to cell; each step caught the light on its own,
    # a striped line down the toy's side.
    mesh = model3d.relief_mesh(model3d.build_relief(*disk_toy(), max_side=64))

    def roughness():
        normals = model3d.vertex_normals(mesh.positions, mesh.triangles)
        key = np.round(mesh.positions.astype(np.float64) * 1e6).astype(np.int64)
        _, weld, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        seam = count[weld.ravel()] >= 2
        tri = mesh.triangles
        turns = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = tri[:, i], tri[:, j]
            both = seam[a] & seam[b] & (weld.ravel()[a] != weld.ravel()[b])
            turns.append(np.degrees(np.arccos(np.clip((normals[a[both]] * normals[b[both]]).sum(1), -1, 1))))
        return float(np.concatenate(turns).mean())

    smooth = roughness()
    monkeypatch.setattr(model3d, "SEAM_SMOOTHING", 0)
    stepped = roughness()
    assert smooth < 0.5 * stepped


def test_the_front_curves_down_to_the_seam_instead_of_ending_in_a_wall():
    # Blurring the shape carried the middle's height out to the outline: the
    # front ended about ten cells up and dropped straight to the seam, a line
    # down the toy's side.
    relief = model3d.build_relief(*disk_toy(384))
    m = relief.mask
    p = np.pad(m, 1)
    edge = m & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
    assert np.percentile(relief.front[edge], 90) < 4.0
    assert relief.front.max() > 40  # still a full, puffy toy


def test_a_rounded_band_joins_the_front_and_back():
    relief = model3d.build_relief(*disk_toy(), max_side=64)
    mesh = model3d.relief_mesh(relief)
    normals = model3d.mesh_normals(mesh)
    side = np.abs(normals[:, 2]) < 0.2
    assert side.any()  # the band's middle faces sideways
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)
    # the front and back outlines are apart: only the band's middle row is at
    # the toy's mid-plane, where a pinch used to join them
    z = np.abs(mesh.positions[:, 2])
    assert z[z > 1e-9].min() > 0.2 * model3d.EDGE_HALF / relief.mask.shape[0]


def person_toy():
    """A tall doll on the studio grey: brown hair round a skin face, a white
    shirt with skin arms at its sides, blue legs. Returns rgb, alpha, face box."""
    w, h = 96, 256
    rgb = Image.new("RGB", (w, h), model3d.VIDEO_BACKGROUND)
    alpha = Image.new("L", (w, h), 0)
    d, a = ImageDraw.Draw(rgb), ImageDraw.Draw(alpha)
    skin, hair, shirt, jeans = (225, 180, 150), (110, 70, 40), (245, 245, 245), (40, 70, 160)
    for part, colour in (((22, 2, 74, 60), hair), ((14, 60, 82, 140), skin), ((24, 60, 72, 140), shirt),
                         ((26, 140, 70, 248), jeans)):
        d.rectangle(part, fill=colour)
        a.rectangle(part, fill=255)
    face = (38, 20, 58, 44)
    d.rectangle(face, fill=skin)
    return rgb, alpha, face


def test_a_persons_back_is_dressed_like_the_front_without_the_face():
    rgb, alpha, face = person_toy()
    filled = model3d.fill_outside(rgb, alpha)
    animal = np.asarray(model3d.back_colours(filled, alpha), dtype=np.float32)
    person = np.asarray(model3d.back_colours(filled, alpha, person=True, face=face), dtype=np.float32)
    shirt, hair, jeans = np.array((245, 245, 245)), np.array((110, 70, 40)), np.array((40, 70, 160))
    assert abs(person[100, 48] - shirt).max() < 30   # the shirt's back, not the arms' skin
    assert abs(animal[100, 48] - shirt).max() > 30   # which the sides spread over it
    assert abs(person[34, 48] - hair).max() < 40     # hair on the back of the head
    assert abs(person[200, 48] - jeans).max() < 40
    # Without a face found, the head keeps the front's flat colours.
    no_face = np.asarray(model3d.back_colours(filled, alpha, person=True), dtype=np.float32)
    assert abs(no_face[34, 48] - hair).max() > 40
    # build_relief carries the face box through its padding and crop.
    relief = model3d.build_relief(rgb, alpha, None, max_side=64, person=True, face=face)
    atlas = np.asarray(relief.atlas, dtype=np.float32)
    aw, ah = atlas.shape[1] // 2, atlas.shape[0]
    head = atlas[int(ah * 0.12), aw + aw // 2]
    assert abs(head - hair).max() < 40


def test_without_depth_or_scipy_still_builds(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_scipy(name, *args, **kw):
        if name.startswith("scipy"):
            raise ImportError(name)
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    relief = model3d.build_relief(*disk_toy(depth=False), max_side=48)
    h, w = relief.mask.shape
    assert relief.front[h // 2, w // 2] > 0
    model3d.relief_mesh(relief)


def test_mesh_is_closed_and_faces_outwards(mesh):
    counts = welded_edges(mesh)
    assert (counts == 2).all()  # every edge joins exactly two triangles: watertight
    p = mesh.positions.astype(np.float64)
    t = mesh.triangles.astype(np.int64)
    volume = np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
    assert volume > 0  # counter-clockwise from outside
    assert mesh.positions[:, 2].max() > 0 > mesh.positions[:, 2].min()
    assert np.isclose(np.ptp(mesh.positions[:, 1]), 1.0, atol=0.15)  # about 1 unit tall
    assert ((mesh.uvs >= 0) & (mesh.uvs <= 1)).all()


def test_empty_cut_out_is_refused():
    rgb = Image.new("RGB", (32, 32))
    with pytest.raises(ValueError):
        model3d.build_relief(rgb, Image.new("L", (32, 32), 0), None)


def test_glb_file_is_valid(mesh, tmp_path):
    path = tmp_path / "toy.glb"
    model3d.save_model(mesh, str(path))
    data = path.read_bytes()
    magic, version, total = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and version == 2 and total == len(data)
    js_len, js_type = struct.unpack("<II", data[12:20])
    assert js_type == 0x4E4F534A and js_len % 4 == 0
    doc = json.loads(data[20:20 + js_len])
    bin_len, bin_type = struct.unpack("<II", data[20 + js_len:28 + js_len])
    assert bin_type == 0x004E4942 and bin_len == doc["buffers"][0]["byteLength"]
    binary = data[28 + js_len:]
    assert len(binary) == bin_len

    acc = doc["accessors"]
    count = len(mesh.positions)
    assert [a["count"] for a in acc[:3]] == [count] * 3
    assert acc[3]["count"] == mesh.triangles.size
    for view in doc["bufferViews"]:
        assert view["byteOffset"] % 4 == 0 and view["byteOffset"] + view["byteLength"] <= bin_len
    pos_view = doc["bufferViews"][0]
    pos = np.frombuffer(binary, np.float32, count * 3, pos_view["byteOffset"]).reshape(-1, 3)
    assert np.allclose(pos.min(axis=0), acc[0]["min"]) and np.allclose(pos.max(axis=0), acc[0]["max"])
    assert pos[:, 1].min() == pytest.approx(0, abs=1e-6)  # standing on the ground
    assert pos[:, 1].max() == pytest.approx(model3d.GLB_HEIGHT_M, rel=0.15)
    idx_view = doc["bufferViews"][3]
    idx = np.frombuffer(binary, np.uint32, acc[3]["count"], idx_view["byteOffset"])
    assert idx.max() < count

    import io

    img_view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    png = binary[img_view["byteOffset"]:img_view["byteOffset"] + img_view["byteLength"]]
    assert Image.open(io.BytesIO(png)).size == mesh.atlas.size


def test_stl_file_is_valid(mesh, tmp_path):
    path = tmp_path / "toy.stl"
    model3d.save_model(mesh, str(path))
    data = path.read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    assert count == len(mesh.triangles) and len(data) == 84 + 50 * count
    verts = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                     ("a", "<u2")]))["v"].reshape(-1, 3)
    assert verts[:, 2].min() == pytest.approx(0, abs=1e-3)  # lying on the print bed
    assert np.ptp(verts[:, 1]) == pytest.approx(model3d.STL_HEIGHT_MM, rel=0.15)


def test_usdz_file_is_valid(mesh, tmp_path):
    import re
    import zipfile
    path = tmp_path / "toy.usdz"
    model3d.save_model(mesh, str(path))
    data = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        assert [i.filename for i in infos] == ["model.usda", "textures/vinyl.png"]
        assert z.testzip() is None
        for info in infos:
            assert info.compress_type == zipfile.ZIP_STORED
            name_len, extra_len = struct.unpack("<HH", data[info.header_offset + 26:
                                                           info.header_offset + 30])
            assert (info.header_offset + 30 + name_len + extra_len) % 64 == 0
        usda = z.read("model.usda").decode()
        png = z.read("textures/vinyl.png")
    assert usda.startswith("#usda 1.0") and 'defaultPrim = "Root"' in usda
    counts = re.search(r"faceVertexCounts = \[([^\]]*)\]", usda).group(1).split(", ")
    assert counts == ["3"] * len(mesh.triangles)
    indices = re.search(r"faceVertexIndices = \[([^\]]*)\]", usda).group(1).split(", ")
    assert len(indices) == 3 * len(mesh.triangles)
    assert max(map(int, indices)) == len(mesh.positions) - 1
    points = re.search(r"point3f\[\] points = \[([^\]]*)\]", usda).group(1)
    assert points.count("(") == len(mesh.positions)
    ys = [float(p.split(", ")[1]) for p in re.findall(r"\(([^)]*)\)", points)]
    assert min(ys) == pytest.approx(0, abs=1e-6)  # standing on the floor
    assert max(ys) == pytest.approx(model3d.GLB_HEIGHT_M, rel=0.15)
    assert Image.open(io.BytesIO(png)).size == mesh.atlas.size


def test_renders_from_any_angle(mesh):
    renderer = model3d.TurntableRenderer(mesh)
    front = renderer.render(0, size=96)
    assert front.size == (96, 96) and front.mode == "RGBA"
    a = np.asarray(front)
    assert a[48, 48, 3] == 255 and a[0, 0, 3] == 0  # the toy in the middle, clear around it
    assert a[48, 48, 0] > a[48, 48, 2]               # orange
    side = np.asarray(renderer.render(90, size=96))[:, :, 3]
    covered_front, covered_side = (a[:, :, 3] > 128).sum(), (side > 128).sum()
    assert 0 < covered_side < covered_front          # thinner seen from the side
    holes = (side[20:76, 46:50] < 128).sum()
    assert holes == 0                                # no gaps in the middle of the body
    behind = np.asarray(renderer.render(180, size=96))
    assert behind[48, 48, 3] == 255


def test_turntable_angles():
    spin = model3d.turntable_angles(model3d.MOTION_SPIN, 8)
    assert spin[0] == 0 and spin[4] == 180 and len(spin) == 8
    sway = model3d.turntable_angles(model3d.MOTION_SWAY, 8)
    assert max(sway) == pytest.approx(model3d.SWAY_DEGREES) and min(sway) > -model3d.SWAY_DEGREES - 1e-6


@pytest.mark.parametrize("ext", [".gif", ".webp"])
def test_turntable_without_ffmpeg(mesh, tmp_path, ext):
    path = tmp_path / f"spin{ext}"
    seen = []
    frames = model3d.write_turntable(model3d.TurntableRenderer(mesh), str(path), size=64,
                                     seconds=0.5, fps=8, progress=lambda k, n: seen.append(k))
    assert frames == 4 and seen == [1, 2, 3, 4]
    with Image.open(path) as video:
        assert video.n_frames == 4 and video.size == (64, 64)


def test_mp4_turntable(mesh, tmp_path):
    if model3d.ffmpeg_path() is None:
        pytest.skip("no ffmpeg")
    path = tmp_path / "spin.mp4"
    assert model3d.write_turntable(model3d.TurntableRenderer(mesh), str(path), size=65,
                                   seconds=0.5, fps=8) == 4
    assert path.read_bytes()[4:8] == b"ftyp"


def test_video_codec_falls_back_to_what_ffmpeg_has():
    full = frozenset({"libx264", "mpeg4", "libvpx-vp9", "libvpx"})
    assert model3d.video_codec_args(".mp4", full)[:2] == ["-c:v", "libx264"]
    assert "+faststart" in model3d.video_codec_args(".mp4", full)
    # The Flatpak runtime without its codecs-extra add-on has no H.264 encoder.
    assert model3d.video_codec_args(".mp4", frozenset({"mpeg4"}))[:2] == ["-c:v", "mpeg4"]
    assert model3d.video_codec_args(".webm", frozenset({"libvpx"}))[:2] == ["-c:v", "libvpx"]
    assert model3d.video_codec_args(".webm", frozenset({"mpeg4"})) is None


def test_mp4_with_only_the_built_in_encoder(mesh, tmp_path, monkeypatch):
    exe = model3d.ffmpeg_path()
    if exe is None or "mpeg4" not in model3d.ffmpeg_encoders(exe):
        pytest.skip("no ffmpeg")
    monkeypatch.setattr(model3d, "ffmpeg_encoders", lambda _exe: frozenset({"mpeg4"}))
    path = tmp_path / "spin.mp4"
    assert model3d.write_turntable(model3d.TurntableRenderer(mesh), str(path), size=64,
                                   seconds=0.5, fps=8) == 4
    assert path.read_bytes()[4:8] == b"ftyp"


def test_ffmpeg_without_a_usable_encoder_says_what_to_do(mesh, tmp_path, monkeypatch):
    monkeypatch.setattr(model3d, "ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(model3d, "ffmpeg_encoders", lambda _exe: frozenset())
    with pytest.raises(model3d.VideoError, match="webp"):
        model3d.write_turntable(model3d.TurntableRenderer(mesh), str(tmp_path / "a.webm"),
                                size=32, seconds=0.25, fps=8)
    assert not (tmp_path / "a.webm").exists()


def test_mp4_without_ffmpeg_says_what_to_do(mesh, tmp_path, monkeypatch):
    monkeypatch.setattr(model3d, "ffmpeg_path", lambda: None)
    with pytest.raises(model3d.VideoError, match="webp"):
        model3d.write_turntable(model3d.TurntableRenderer(mesh), str(tmp_path / "a.mp4"),
                                size=32, seconds=0.25, fps=8)


def test_unknown_video_type_and_cancelling(mesh, tmp_path):
    renderer = model3d.TurntableRenderer(mesh)
    with pytest.raises(model3d.VideoError):
        model3d.write_turntable(renderer, str(tmp_path / "a.avi"))
    for ext in (".webp",) + ((".mp4",) if model3d.ffmpeg_path() else ()):
        path = tmp_path / f"stop{ext}"
        assert model3d.write_turntable(renderer, str(path), size=32, seconds=1, fps=8,
                                       cancelled=lambda: True) == 0
        assert not path.exists()  # nothing half-written is left behind


def test_viewer_helpers(monkeypatch):
    pytest.importorskip("gi")
    try:
        import viewer3d
    except (ImportError, ValueError):
        pytest.skip("GTK 4 / libadwaita not available")
    assert viewer3d.model_path("/x/toy") == "/x/toy.glb"
    assert viewer3d.model_path("/x/toy.stl") == "/x/toy.stl"
    assert viewer3d.model_path("/x/toy", ".usdz") == "/x/toy.usdz"
    assert viewer3d.file_size(4_200_000) == "4.2 MB" and viewer3d.file_size(52_000) == "52 KB"
    assert viewer3d.model_label(1, 3_000_000) == "STL (3.0 MB)" and viewer3d.model_label(2) == "USDZ"
    monkeypatch.setattr(model3d, "ffmpeg_path", lambda: None)
    assert viewer3d.video_name().endswith(".webp")
    monkeypatch.setattr(model3d, "ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    assert viewer3d.video_name().endswith(".mp4")


def test_heights_near_the_outline_are_evened_out():
    # A staircase outline ripples the steep heights next to it: a few rounds
    # of averaging smooth them there, and leave the outline and the middle be.
    mask = np.zeros((60, 60), bool)
    for y in range(8, 52):
        mask[y, 8:30 + (y // 3) % 2 * 3] = True  # steps on the right
    touch = mask.copy()
    inner = mask.copy()
    inner[:, :-1] &= mask[:, 1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:-1] &= mask[1:]
    inner[1:] &= mask[:-1]
    rng = np.random.default_rng(0)
    height = np.where(inner, 10.0 + rng.normal(0, 1, mask.shape), 0.0)
    relaxed = model3d._relax_near_rim(height, inner, touch)
    rim = touch & ~inner
    assert np.array_equal(relaxed[rim], height[rim])
    near = inner & ~np.pad(inner, 1)[2:, 1:-1] | inner & ~np.pad(inner, 1)[:-2, 1:-1]
    assert relaxed[near].std() < height[near].std() * 0.7
    far = np.zeros_like(mask)
    far[25:35, 16:20] = True  # deeper than EDGE_RELAX from every edge
    far &= inner
    assert np.array_equal(relaxed[far], height[far])
