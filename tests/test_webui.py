"""Phone access: the option parsing, the job queue and the HTTP API, with a
fake engine (no GPU, no GTK)."""
import http.client
import io
import json
import os
import sys
import threading
import time

import pytest

Image = pytest.importorskip("PIL.Image")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import webui  # noqa: E402
from core import MorphCancelled, TURBO_STEPS  # noqa: E402


class FakeEngine:
    def __init__(self, gate=None, fail=False):
        self.calls = []
        self.cache = "app-cache"
        self.gate = gate
        self.fail = fail

    def get_cache(self):
        return self.cache

    def set_cache(self, cache):
        self.cache = cache

    def prefetch_scorer(self):
        self.prefetched = True

    def morph(self, img, params, status_cb=None, step_cb=None, cancel_event=None):
        self.calls.append((img.size, params))
        self.cache = "phone-cache"
        if status_cb:
            status_cb("Rendering...")
        for i in range(3):
            if self.gate is not None:
                self.gate.wait(5)
            if cancel_event is not None and cancel_event.is_set():
                raise MorphCancelled()
            if step_cb:
                step_cb(i + 1, 3)
        if self.fail:
            raise RuntimeError("out of memory")
        shade = params.seed % 256
        return Image.new("RGB", (64, 64), (shade, 0, 0))

    def toy_scores(self, images, source=None, keep_hair=False, check_colours=False, subject_mask=None,
                   studio=None, **_kw):
        # The reddest result wins.
        return [float(im.getpixel((0, 0))[0]) for im in images]


def photo_bytes(size=(300, 200), fmt="JPEG"):
    out = io.BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(out, format=fmt)
    return out.getvalue()


def wait_for(service, job_id, states=(webui.DONE, webui.FAILED, webui.CANCELLED), timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        status = service.status(job_id)
        if status["state"] in states:
            return status
        time.sleep(0.02)
    raise AssertionError(f"job stuck: {service.status(job_id)}")


# ------------------------------------------------------------- options

def test_params_from_options_defaults():
    params, count = webui.params_from_options({})
    assert count == 1
    assert params.vinyl_style == "natural" and params.bg_mode == "original"
    assert params.steps == 30 and not params.turbo
    assert params.output_size == webui.OUTPUT_SIZE_GENERATION


def test_params_from_options_choices():
    params, count = webui.params_from_options({
        "subject_type": "pet", "subject": "  white   puppy ", "finish": "tinted", "tint": "#ff8000",
        "quality": "turbo", "background": "transparent", "variations": "4"})
    assert count == 4
    assert (params.inflation, params.vinyl_strength) == webui.SUBJECT_TYPES["pet"]
    assert params.subject == "white puppy" and params.subject_type == "pet"
    assert params.tint_rgb == (255, 128, 0)
    assert params.turbo and params.steps == TURBO_STEPS
    assert params.bg_mode == "transparent"


@pytest.mark.parametrize("opts", [
    {"finish": "gold"}, {"quality": "ultra"}, {"variations": "3"}, {"background": "space"},
    {"subject_type": "dragon"}, {"tint": "zzzzzz"}, {"tint": "#fff"}, {"subject": "x" * 81},
])
def test_params_from_options_rejects_bad_values(opts):
    with pytest.raises(webui.OptionError):
        webui.params_from_options(opts)


def test_params_keep_the_computers_look_but_not_its_photo():
    from core import MorphParams

    base = MorphParams(gloss=0.3, seam_prominence=0.2, shape_guide=0.9, lora_path="/loras/toy.safetensors",
                       inflation=0.4, vinyl_strength=0.6, manual_valve=True, subject_mask=object(),
                       subject="the computer's photo", valve_style="tube", detail_pass=True)
    params, _ = webui.params_from_options({"finish": "metallic"}, base)
    assert (params.gloss, params.seam_prominence, params.shape_guide) == (0.3, 0.2, 0.9)
    assert params.lora_path == "/loras/toy.safetensors" and params.valve_style == "tube"
    assert (params.inflation, params.vinyl_strength) == (0.4, 0.6)  # "Other" keeps the sliders
    assert not params.manual_valve and params.subject_mask is None and params.subject == ""
    assert params.vinyl_style == "metallic"
    pet, _ = webui.params_from_options({"subject_type": "pet"}, base)
    assert (pet.inflation, pet.vinyl_strength) == webui.SUBJECT_TYPES["pet"]
    assert webui.options(base)["lora"] == "toy.safetensors" and webui.options()["lora"] is None


def test_the_phone_can_place_the_valves():
    from core import MorphParams

    params, _ = webui.params_from_options({"valve": "0.25,0.8"})
    assert params.manual_valve and params.valve_xy == (0.25, 0.8)
    two, _ = webui.params_from_options({"valve": "0.1,0.2", "valve2": "0.9,0.3"},
                                       MorphParams(extra_valve=True))
    assert two.manual_valve and two.valve_xy == (0.1, 0.2) and two.valve2_xy == (0.9, 0.3)
    # Without a position the valve is placed automatically, as before
    assert not webui.params_from_options({})[0].manual_valve


@pytest.mark.parametrize("opts", [
    {"valve": "1.2,0.5"}, {"valve": "0.5"}, {"valve": "a,b"}, {"valve": "nan,0.5"}, {"valve": "-0.1,0.5"},
    {"valve2": "0.5,0.5"}, {"valve": "0.5,0.5", "valve2": "0.5,2"},
])
def test_bad_valve_positions_are_refused(opts):
    with pytest.raises(webui.OptionError):
        webui.params_from_options(opts)


def test_the_page_is_told_how_many_valves_to_place():
    from core import MorphParams

    assert webui.options()["valves"] == 1
    assert webui.options(MorphParams(extra_valve=True))["valves"] == 2
    assert webui.options(MorphParams(valve_style="none", extra_valve=True))["valves"] == 0


def test_options_match_what_params_accept():
    opts = webui.options()
    for key, items in (("finish", opts["finishes"]), ("quality", opts["qualities"]),
                       ("background", opts["backgrounds"]), ("subject_type", opts["subject_types"])):
        for value, _label in items:
            webui.params_from_options({key: value})


def test_prepare_photo_rotates_and_shrinks():
    img = Image.new("RGB", (4000, 1000), (1, 2, 3))
    exif = img.getexif()
    exif[0x0112] = 6  # stored sideways: rotate 90 degrees to show it
    out = io.BytesIO()
    img.save(out, format="JPEG", exif=exif)
    photo = webui.prepare_photo(out.getvalue())
    assert photo.mode == "RGB"
    assert photo.size == (512, webui.MAX_PHOTO_SIDE)


def test_prepare_photo_rejects_non_images():
    with pytest.raises(webui.OptionError):
        webui.prepare_photo(b"not a photo")


# ------------------------------------------------------------- service

def test_service_runs_a_job_and_restores_the_app_cache():
    engine = FakeEngine()
    service = webui.MorphService(engine)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (100, 80)), params, 1)
    status = wait_for(service, job.id)
    assert status["state"] == webui.DONE
    assert status["seed"] is not None
    got = service.get(job.id)
    assert Image.open(io.BytesIO(got.png)).size == (64, 64)
    assert Image.open(io.BytesIO(got.thumb)).format == "JPEG"
    assert got.photo is None
    assert engine.cache == "app-cache"
    assert [j["id"] for j in service.recent()] == [job.id]
    service.stop()


def test_service_keeps_the_most_toy_like_variation():
    engine = FakeEngine()
    service = webui.MorphService(engine)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (100, 80)), params, 4)
    status = wait_for(service, job.id)
    assert len(engine.calls) == 4
    assert engine.prefetched  # fetched the picking model while the results were made
    best_seed = max((p.seed for _, p in engine.calls), key=lambda s: s % 256)
    assert status["seed"] == best_seed
    service.stop()


def test_service_shows_how_far_a_first_download_has_got():
    # A first morph downloads the models: the phone's bar fills with it.
    engine = FakeEngine(gate=threading.Event())
    seen = []
    real_morph = engine.morph

    def morph(img, params, status_cb=None, **kw):
        engine.download_fraction = 0.25
        status_cb("Downloading the AI models (first time only): 1.0 of 4.0 GB")
        seen.append(service.get(job.id).to_json()["download"])
        engine.download_fraction = None
        return real_morph(img, params, status_cb=status_cb, **kw)

    engine.morph = morph
    service = webui.MorphService(engine)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (100, 80)), params, 1)
    engine.gate.set()
    status = wait_for(service, job.id)
    assert seen == [0.25]
    assert status["download"] == 0.0 and status["state"] == webui.DONE
    assert "s.download > 0" in webui.PAGE
    service.stop()


def test_service_reports_failures():
    service = webui.MorphService(FakeEngine(fail=True))
    params, _ = webui.params_from_options({})
    status = wait_for(service, service.submit(Image.new("RGB", (10, 10)), params, 1).id)
    assert status["state"] == webui.FAILED
    assert "out of memory" in status["message"]
    service.stop()


def test_service_cancels_running_and_queued_jobs():
    gate = threading.Event()
    engine = FakeEngine(gate=gate)
    service = webui.MorphService(engine)
    params, _ = webui.params_from_options({})
    first = service.submit(Image.new("RGB", (10, 10)), params, 1)
    second = service.submit(Image.new("RGB", (10, 10)), params, 1)
    wait_for(service, first.id, states=(webui.RUNNING,))
    assert service.status(second.id)["position"] == 1
    assert service.cancel(second.id)
    assert service.status(second.id)["state"] == webui.CANCELLED
    assert service.cancel(first.id)
    gate.set()
    assert wait_for(service, first.id)["state"] == webui.CANCELLED
    assert not service.cancel(first.id)
    assert len(engine.calls) == 1
    service.stop()


def test_service_waits_while_the_app_is_busy():
    busy = threading.Event()
    busy.set()
    changes = []
    service = webui.MorphService(FakeEngine(), can_start=lambda: not busy.is_set(),
                                 on_change=changes.append)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (10, 10)), params, 1)
    time.sleep(0.3)
    status = service.status(job.id)
    assert status["state"] == webui.QUEUED
    assert "busy" in status["message"]
    busy.clear()
    assert wait_for(service, job.id)["state"] == webui.DONE
    time.sleep(0.05)
    assert changes[0] is not None and changes[0].id == job.id and changes[-1] is None
    service.stop()


def test_service_waits_for_the_shared_engine_lock():
    lock = threading.Lock()
    lock.acquire()  # the app is morphing
    service = webui.MorphService(FakeEngine(), engine_lock=lock)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (10, 10)), params, 1)
    time.sleep(0.3)
    assert service.status(job.id)["state"] == webui.QUEUED
    lock.release()
    assert wait_for(service, job.id)["state"] == webui.DONE
    time.sleep(0.05)
    assert lock.acquire(blocking=False)  # released after the job
    service.stop()


def test_service_forgets_old_results():
    service = webui.MorphService(FakeEngine())
    params, _ = webui.params_from_options({})
    ids = []
    for _ in range(webui.KEEP_JOBS + 3):
        ids.append(service.submit(Image.new("RGB", (10, 10)), params, 1).id)
        wait_for(service, ids[-1])
    assert len(service.recent()) == webui.KEEP_JOBS
    assert service.get(ids[0]) is None
    service.stop()


# ------------------------------------------------------------- HTTP

@pytest.fixture
def server():
    srv = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0, pin="123456")
    srv.start()
    yield srv
    srv.stop()


def request(srv, method, path, body=None, headers=None, cookie=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    headers = dict(headers or {})
    if cookie:
        headers["Cookie"] = cookie
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp, data


def login(srv, pin="123456"):
    resp, data = request(srv, "POST", "/api/login", json.dumps({"pin": pin}),
                         {"Content-Type": "application/json"})
    cookie = resp.getheader("Set-Cookie")
    return resp, (cookie.split(";")[0] if cookie else None)


def test_page_and_manifest_are_public(server):
    resp, body = request(server, "GET", "/")
    assert resp.status == 200 and b"Vinyl-Morph" in body
    assert "default-src 'self'" in resp.getheader("Content-Security-Policy")
    resp, body = request(server, "GET", "/manifest.webmanifest")
    assert json.loads(body)["start_url"] == "/"
    resp, body = request(server, "GET", "/icon.svg")
    assert resp.status == 200 and b"<svg" in body


def test_api_needs_the_pin(server):
    resp, _ = request(server, "GET", "/api/options")
    assert resp.status == 401
    resp, _ = request(server, "POST", "/api/morph", photo_bytes())
    assert resp.status == 401
    resp, _ = request(server, "GET", "/api/options", cookie="vm_session_http=made-up")
    assert resp.status == 401
    resp, body = request(server, "GET", "/api/session")
    assert json.loads(body) == {"authorized": False}


def test_login_sets_an_httponly_cookie(server):
    resp, cookie = login(server)
    assert resp.status == 200
    assert "HttpOnly" in resp.getheader("Set-Cookie") and "SameSite=Strict" in resp.getheader("Set-Cookie")
    resp, body = request(server, "GET", "/api/session", cookie=cookie)
    assert json.loads(body) == {"authorized": True}
    # Plain HTTP uses its own name: a phone may still hold a Secure "vm_session"
    # from an encrypted session, which a plain-HTTP page isn't allowed to replace.
    assert cookie.startswith("vm_session_http=")
    tls_cookie = "vm_session=" + cookie.split("=", 1)[1]
    resp, body = request(server, "GET", "/api/session", cookie=tls_cookie)
    assert json.loads(body) == {"authorized": False}
    resp, body = request(server, "GET", "/api/options", cookie=cookie)
    assert resp.status == 200 and json.loads(body)["variations"] == [1, 2, 4]


def test_log_out_forgets_the_login(server):
    _, cookie = login(server)
    resp, _ = request(server, "POST", "/api/logout", b"", cookie=cookie)
    assert resp.status == 200 and "Max-Age=0" in resp.getheader("Set-Cookie")
    resp, body = request(server, "GET", "/api/session", cookie=cookie)
    assert json.loads(body) == {"authorized": False}
    resp, _ = request(server, "POST", "/api/logout", b"")  # logged out already: fine
    assert resp.status == 200


def test_a_new_pin_logs_phones_out(server):
    _, cookie = login(server)
    old = server.pin
    new = server.new_pin()
    assert new != old and server.pin == new and len(new) == 6 and new.isdigit()
    resp, _ = request(server, "GET", "/api/options", cookie=cookie)
    assert resp.status == 401
    assert login(server, old)[0].status == 403
    assert login(server, new)[0].status == 200


def test_wrong_pins_lock_the_address_out(server):
    for _ in range(webui.PIN_TRIES):
        resp, cookie = login(server, "000000")
        assert resp.status == 403 and cookie is None
    resp, cookie = login(server)  # even the right PIN, for now
    assert resp.status == 429 and cookie is None


def test_morph_over_http(server):
    _, cookie = login(server)
    resp, body = request(server, "POST", "/api/morph?finish=glitter&variations=2&quality=fast",
                         photo_bytes(), {"Content-Type": "image/jpeg"}, cookie)
    assert resp.status == 200, body
    job = json.loads(body)
    status = wait_for(server.service, job["id"])
    assert status["state"] == webui.DONE
    _, params = server.service.engine.calls[-1]
    assert params.vinyl_style == "glitter" and params.steps == 15
    resp, body = request(server, "GET", f"/api/jobs/{job['id']}", cookie=cookie)
    assert json.loads(body)["state"] == "done"
    resp, png = request(server, "GET", f"/api/jobs/{job['id']}/result?download=1", cookie=cookie)
    assert resp.getheader("Content-Type") == "image/png"
    assert resp.getheader("Content-Disposition").startswith("attachment;")
    assert Image.open(io.BytesIO(png)).size == (64, 64)
    resp, _ = request(server, "GET", f"/api/jobs/{job['id']}/thumb", cookie=cookie)
    assert resp.getheader("Content-Type") == "image/jpeg"
    resp, body = request(server, "GET", "/api/jobs", cookie=cookie)
    assert [j["id"] for j in json.loads(body)] == [job["id"]]


def test_morph_rejects_bad_requests(server):
    _, cookie = login(server)
    resp, body = request(server, "POST", "/api/morph?finish=gold", photo_bytes(), cookie=cookie)
    assert resp.status == 400 and "finish" in json.loads(body)["error"]
    resp, body = request(server, "POST", "/api/morph", b"hello", cookie=cookie)
    assert resp.status == 400
    resp, _ = request(server, "POST", "/api/morph", None,
                      {"Content-Length": str(webui.MAX_UPLOAD + 1)}, cookie)
    assert resp.status == 413
    resp, _ = request(server, "GET", "/api/jobs/nope", cookie=cookie)
    assert resp.status == 404
    resp, _ = request(server, "POST", "/api/jobs/nope/cancel", b"", cookie=cookie)
    assert resp.status == 409


def test_morphs_use_the_base_params_of_the_moment():
    from core import MorphParams

    look = {"params": MorphParams(gloss=0.2)}
    srv = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0, pin="123456",
                            base_params=lambda: look["params"])
    srv.start()
    try:
        _, cookie = login(srv)
        resp, body = request(srv, "POST", "/api/morph", photo_bytes(), cookie=cookie)
        wait_for(srv.service, json.loads(body)["id"])
        look["params"] = MorphParams(gloss=0.9, lora_path="/x/toy.safetensors")
        resp, body = request(srv, "GET", "/api/options", cookie=cookie)
        assert json.loads(body)["lora"] == "toy.safetensors"
        resp, body = request(srv, "POST", "/api/morph", photo_bytes(), cookie=cookie)
        wait_for(srv.service, json.loads(body)["id"])
        assert [p.gloss for _, p in srv.service.engine.calls] == [0.2, 0.9]
    finally:
        srv.stop()


def test_qr_matrix_structure():
    m = webui.qr_matrix("http://192.168.50.175:8765")
    assert len(m) == 25 and all(len(row) == 25 for row in m)  # version 2
    finder = [True] * 7
    for x0, y0 in ((0, 0), (18, 0), (0, 18)):  # the three finder patterns' outer rings
        assert [m[y0][x] for x in range(x0, x0 + 7)] == finder
        assert [m[y][x0] for y in range(y0, y0 + 7)] == finder
        assert m[y0 + 1][x0 + 1] is False and m[y0 + 3][x0 + 3] is True
    assert [m[6][x] for x in range(8, 17)] == [x % 2 == 0 for x in range(8, 17)]  # timing
    assert m[25 - 8][8] is True  # the dark module
    assert len(webui.qr_matrix("h" * 106)) == 41  # version 6
    with pytest.raises(ValueError):
        webui.qr_matrix("h" * 107)
    lines = webui.qr_text("x").splitlines()
    assert len(lines) == (21 + 4 + 1) // 2 and all(len(line) == 25 for line in lines)


@pytest.mark.parametrize("text", ["http://192.168.50.175:8765", "http://10.0.0.5:8765", "x",
                                  "http://example.local:8765/" + "p" * 40, "h" * 106, "héllo"])
def test_qr_codes_decode(text):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    m = webui.qr_matrix(text)
    img = np.full(((len(m) + 8) * 8,) * 2, 255, np.uint8)
    for y, row in enumerate(m):
        for x, dark in enumerate(row):
            if dark:
                img[(y + 4) * 8:(y + 5) * 8, (x + 4) * 8:(x + 5) * 8] = 0
    assert cv2.QRCodeDetector().detectAndDecode(img)[0] == text


def test_qr_codes_decode_for_every_port(tmp_path):
    """The phone page's address changes with the port: 200 of them, read by
    zbar (OpenCV's reader misses about 1 in 8 of these valid codes)."""
    import shutil
    import subprocess
    if shutil.which("zbarimg") is None:
        pytest.skip("needs zbarimg (zbar)")
    for port in range(40000, 40200):
        text = f"http://192.168.50.175:{port}"
        m = webui.qr_matrix(text)
        img = Image.new("L", (len(m) + 8,) * 2, 255)
        img.putdata([0 if 4 <= y < len(m) + 4 and 4 <= x < len(m) + 4 and m[y - 4][x - 4] else 255
                     for y in range(len(m) + 8) for x in range(len(m) + 8)])
        path = tmp_path / f"{port}.png"
        img.resize((img.width * 6,) * 2, Image.NEAREST).save(path)
    out = subprocess.run(["zbarimg", "-q", "--raw", *sorted(str(p) for p in tmp_path.glob("*.png"))],
                         capture_output=True, text=True).stdout.split()
    assert out == [f"http://192.168.50.175:{port}" for port in range(40000, 40200)]


def _no_cryptography(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("cryptography"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


@pytest.mark.parametrize("maker", ["cryptography", "openssl"])
def test_certificate_is_made_once_per_address(tmp_path, monkeypatch, maker):
    import shutil
    import ssl

    if maker == "cryptography":
        pytest.importorskip("cryptography")
    else:
        if not shutil.which("openssl"):
            pytest.skip("no openssl command")
        _no_cryptography(monkeypatch)
    cert, key = webui.ensure_certificate(str(tmp_path), "127.0.0.1")
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)  # a usable pair
    assert oct(os.stat(key).st_mode & 0o777) == "0o600"
    first = open(cert).read()
    assert webui.ensure_certificate(str(tmp_path), "127.0.0.1") == (cert, key)
    assert open(cert).read() == first  # kept, so the phone's exception lasts
    webui.ensure_certificate(str(tmp_path), "127.0.0.2")
    assert open(cert).read() != first  # a new address gets a new certificate


def test_certificate_without_any_tool(tmp_path, monkeypatch):
    import subprocess

    _no_cryptography(monkeypatch)

    def no_openssl(*_a, **_kw):
        raise FileNotFoundError("openssl")

    monkeypatch.setattr(subprocess, "run", no_openssl)
    with pytest.raises(webui.CertificateError, match="openssl"):
        webui.ensure_certificate(str(tmp_path), "127.0.0.1")


def test_https_server(tmp_path):
    import shutil
    import ssl

    if not shutil.which("openssl"):
        pytest.importorskip("cryptography")
    tls = webui.ensure_certificate(str(tmp_path), "127.0.0.1")
    srv = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0, pin="123456",
                            tls=tls)
    srv.start()
    try:
        assert srv.url().startswith("https://")
        # A plain-HTTP visit to the HTTPS port fails quietly...
        try:
            request(srv, "GET", "/")
        except (http.client.HTTPException, OSError):
            pass
        # ...and encrypted ones work.
        context = ssl.create_default_context(cafile=tls[0])
        context.check_hostname = False  # the certificate names this computer's LAN address

        def secure(method, path, body=None, headers=None):
            conn = http.client.HTTPSConnection("127.0.0.1", srv.port, timeout=5, context=context)
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            return resp, data

        resp, body = secure("GET", "/")
        assert resp.status == 200 and b"Vinyl-Morph" in body
        resp, _ = secure("POST", "/api/login", json.dumps({"pin": "123456"}),
                         {"Content-Type": "application/json"})
        assert resp.status == 200 and "; Secure" in resp.getheader("Set-Cookie")
        # Its own name, so a plain-HTTP session on the same address can still log in
        # (browsers won't let plain HTTP overwrite a Secure cookie).
        assert resp.getheader("Set-Cookie").startswith("vm_session=")
    finally:
        srv.stop()


def test_local_address_is_an_ipv4_address():
    parts = webui.local_address().split(".")
    assert len(parts) == 4 and all(p.isdigit() for p in parts)


# ------------------------------------------------------------- 3D models

class ModelEngine(FakeEngine):
    """Makes a small real 3D model, remembering which result it was asked for."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.model_calls = []
        self.lock = None

    def morph(self, img, params, **kw):
        image = super().morph(img, params, **kw)
        self.cache = f"layers {params.seed}"
        return image

    def toy_model(self, status_cb=None, max_side=None):
        model3d = pytest.importorskip("model3d")
        from PIL import ImageDraw

        self.model_calls.append((self.cache, max_side, self.lock.locked() if self.lock else None))
        rgb = Image.new("RGB", (64, 64), (200, 80, 40))
        alpha = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(alpha).ellipse((8, 8, 56, 56), fill=255)
        return model3d.relief_mesh(model3d.build_relief(rgb, alpha, None, max_side=24))


def test_3d_model_over_http(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(webui, "PHONE_VIDEO_SIZE", 64)
    engine = ModelEngine()
    service = webui.MorphService(engine)
    engine.lock = service.engine_lock
    srv = webui.PhoneServer(service, host="127.0.0.1", port=0, pin="123456")
    srv.start()
    try:
        _, cookie = login(srv)
        resp, body = request(srv, "POST", "/api/morph?variations=2", photo_bytes(), cookie=cookie)
        job = json.loads(body)
        status = wait_for(service, job["id"])
        assert status["model"] == {"state": "", "message": "", "progress": 0.0, "files": [],
                                   "ar": None, "possible": True}
        resp, _ = request(srv, "GET", f"/api/jobs/{job['id']}/model.glb", cookie=cookie)
        assert resp.status == 404  # not made yet
        resp, _ = request(srv, "POST", "/api/jobs/nope/model", cookie=cookie)
        assert resp.status == 409

        resp, body = request(srv, "POST", f"/api/jobs/{job['id']}/model", cookie=cookie)
        assert resp.status == 200 and json.loads(body)["model"]["state"] in ("queued", "running", "done")
        end = time.time() + 30
        while service.status(job["id"])["model"]["state"] not in ("done", "failed"):
            assert time.time() < end, service.status(job["id"])
            time.sleep(0.05)
        model = service.status(job["id"])["model"]
        assert model["state"] == "done", model
        video = ".mp4" if ".mp4" in model["files"] else ".webp"
        assert {".glb", ".usdz", video} == set(model["files"])
        # Built from the kept (redder, second) result, while holding the engine,
        # at the phone's size; the app's own result is put back afterwards.
        kept_seed = status["seed"]
        assert engine.model_calls == [(f"layers {kept_seed}", webui.PHONE_MESH_SIDE, True)]
        assert engine.cache == "app-cache" and not service.engine_lock.locked()

        resp, glb = request(srv, "GET", f"/api/jobs/{job['id']}/model.glb?download=1", cookie=cookie)
        assert resp.getheader("Content-Type") == "model/gltf-binary" and glb[:4] == b"glTF"
        assert resp.getheader("Content-Disposition").startswith("attachment;")
        resp, usdz = request(srv, "GET", f"/api/jobs/{job['id']}/model.usdz", cookie=cookie)
        assert resp.getheader("Content-Type") == "model/vnd.usdz+zip" and usdz[:2] == b"PK"
        resp, whole = request(srv, "GET", f"/api/jobs/{job['id']}/model{video}", cookie=cookie)
        assert resp.status == 200 and resp.getheader("Accept-Ranges") == "bytes"
        # Range requests, which Safari needs to play a video.
        resp, part = request(srv, "GET", f"/api/jobs/{job['id']}/model{video}",
                             headers={"Range": "bytes=0-1"}, cookie=cookie)
        assert resp.status == 206 and part == whole[:2]
        assert resp.getheader("Content-Range") == f"bytes 0-1/{len(whole)}"
        resp, part = request(srv, "GET", f"/api/jobs/{job['id']}/model{video}",
                             headers={"Range": "bytes=-10"}, cookie=cookie)
        assert resp.status == 206 and part == whole[-10:]
        resp, _ = request(srv, "GET", f"/api/jobs/{job['id']}/model{video}",
                          headers={"Range": f"bytes={len(whole)}-"}, cookie=cookie)
        assert resp.status == 416
        resp, _ = request(srv, "GET", f"/api/jobs/{job['id']}/model.stl", cookie=cookie)
        assert resp.status == 404
        # The AR link works without the login (Scene Viewer fetches it itself),
        # and only with the right secret.
        assert model["ar"].startswith("/ar/") and model["ar"].endswith(".glb")
        resp, ar = request(srv, "GET", model["ar"])
        assert resp.status == 200 and ar == glb
        assert resp.getheader("Content-Type") == "model/gltf-binary"
        resp, _ = request(srv, "GET", "/ar/not-the-secret.glb")
        assert resp.status == 404
        # Asking again doesn't build it again.
        assert service.request_model(job["id"]) is None
        time.sleep(0.2)
        assert len(engine.model_calls) == 1
    finally:
        srv.stop()


def test_only_the_latest_results_can_be_made_3d():
    service = webui.MorphService(ModelEngine())
    params, _ = webui.params_from_options({})
    ids = []
    for _ in range(webui.KEEP_3D + 2):
        ids.append(service.submit(Image.new("RGB", (10, 10)), params, 1).id)
        wait_for(service, ids[-1])
    assert not service.status(ids[0])["model"]["possible"]
    assert service.status(ids[-1])["model"]["possible"]
    assert "too old" in service.request_model(ids[0])
    assert service.get(ids[0]).cache is None
    service.stop()


def test_a_failed_3d_model_is_reported_and_frees_the_engine():
    class Broken(ModelEngine):
        def toy_model(self, status_cb=None, max_side=None):
            raise RuntimeError("no depth model")

    engine = Broken()
    service = webui.MorphService(engine)
    params, _ = webui.params_from_options({})
    job = service.submit(Image.new("RGB", (10, 10)), params, 1)
    wait_for(service, job.id)
    assert service.request_model(job.id) is None
    end = time.time() + 5
    while service.status(job.id)["model"]["state"] != "failed":
        assert time.time() < end
        time.sleep(0.02)
    assert "no depth model" in service.status(job.id)["model"]["message"]
    assert not service.engine_lock.locked() and engine.cache == "app-cache"
    # It can be tried again.
    assert service.request_model(job.id) is None
    service.stop()


def test_page_has_the_3d_controls(server):
    _, body = request(server, "GET", "/")
    for needle in (b'id="make3d"', b'rel="ar"', b'id="turntable"', b'id="save-glb"'):
        assert needle in body


def test_the_android_app_finds_the_computer(tmp_path):
    """The app broadcasts a question on the network; the computer answers with
    the page's address and, over HTTPS, the certificate the app should trust."""
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    srv = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0, pin="123456",
                            discovery_port=port)
    srv.start()
    asker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    asker.settimeout(5)
    try:
        asker.sendto(b"hello?", ("127.0.0.1", port))  # not the question: no answer
        asker.sendto(webui.DISCOVERY_QUESTION, ("127.0.0.1", port))
        answer = json.loads(asker.recvfrom(1024)[0])
        assert answer["app"] == "vinyl-morph" and answer["url"] == srv.url()
        assert answer["fingerprint"] is None  # plain HTTP
        assert answer["name"] == socket.gethostname()
        # A second server (another copy of the app) can't take the port: it still serves the page.
        other = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0,
                                  discovery_port=port)
        other.start()
        assert other.discovery is None
        other.stop()
    finally:
        asker.close()
        srv.stop()
    assert srv.discovery is None


def test_the_discovery_answer_carries_the_certificate_fingerprint(tmp_path):
    import hashlib
    import ssl
    try:
        cert, key = webui.ensure_certificate(str(tmp_path), "127.0.0.1")
    except webui.CertificateError:
        pytest.skip("no way to make a certificate here")
    srv = webui.PhoneServer(webui.MorphService(FakeEngine()), host="127.0.0.1", port=0, tls=(cert, key))
    try:
        with open(cert) as f:
            expected = hashlib.sha256(ssl.PEM_cert_to_DER_cert(f.read())).hexdigest()
        assert json.loads(srv.discovery_answer())["fingerprint"] == expected
    finally:
        srv.httpd.server_close()  # never started: stop() would wait for it


def test_the_page_lets_the_android_app_share_and_open_ar():
    assert "window.VinylMorphApp" in webui.PAGE
    assert "APP.share(" in webui.PAGE and "APP.viewInRoom(" in webui.PAGE


def test_the_page_tells_the_android_app_about_morphs():
    # It keeps the app awake while morphing, says when it's done, and hands
    # over each finished toy, and only calls what the installed app has.
    for call in ("app.busy(", "app.finished(", "app.keep("):
        assert call in webui.PAGE
    for check in ("typeof app.busy ", "typeof app.finished ", "typeof app.keep "):
        assert check in webui.PAGE


def test_android_browsers_are_offered_the_app_and_ar():
    url = webui.android_apk_url()
    assert url.endswith(f"/v{webui.__version__}/Vinyl-Morph-{webui.__version__}.apk")
    assert f'href="{url}"' in webui.PAGE and "__APK_URL__" not in webui.PAGE
    # Google's AR viewer, from Chrome on Android, over plain HTTP only
    assert "intent://arvr.google.com/scene-viewer/1.0?file=" in webui.PAGE
    assert 'location.protocol === "http:"' in webui.PAGE


IP_OUTPUT = """1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever
2: enp14s0    inet 192.168.50.175/24 brd 192.168.50.255 scope global enp14s0\\       valid_lft forever
4: tailscale0    inet 100.101.7.42/32 scope global tailscale0\\       valid_lft forever preferred_lft forever
"""


def test_the_tailscale_address_is_found():
    assert webui.tailnet_address(IP_OUTPUT) == "100.101.7.42"
    # Without Tailscale (and 100.x addresses outside its range): none
    assert webui.tailnet_address(IP_OUTPUT.replace("100.101.7.42", "100.128.0.1")) is None
    assert webui.tailnet_address("") is None
    assert webui.tailnet_address("garbage inet\nmore") is None
    assert webui._in_tailnet("100.64.0.1") and webui._in_tailnet("100.127.255.254")
    assert not webui._in_tailnet("100.63.255.255") and not webui._in_tailnet("10.0.0.1")
    assert not webui._in_tailnet("100.64.0.999") and not webui._in_tailnet("fd7a::1")


def test_the_away_address_uses_the_servers_scheme_and_port(monkeypatch):
    from types import SimpleNamespace
    plain, encrypted = SimpleNamespace(https=False, port=8765), SimpleNamespace(https=True, port=9000)
    monkeypatch.setattr(webui, "tailnet_address", lambda: None)
    assert webui.PhoneServer.away_url(plain) is None
    monkeypatch.setattr(webui, "tailnet_address", lambda: "100.101.7.42")
    assert webui.PhoneServer.away_url(plain) == "http://100.101.7.42:8765"
    assert webui.PhoneServer.away_url(encrypted) == "https://100.101.7.42:9000"


def test_finished_results_are_kept_for_after_a_restart(tmp_path):
    import results_store
    store = results_store.ResultStore(str(tmp_path / "phone"), webui.KEEP_JOBS)
    service = webui.MorphService(FakeEngine(), store=store)
    params, _ = webui.params_from_options({"subject": "corgi"})
    job = service.submit(Image.new("RGB", (100, 80)), params, 1)
    wait_for(service, job.id)
    png = service.get(job.id).png
    service.stop()

    # Vinyl-Morph restarts: the result is listed again, viewable, not 3D-able
    again = webui.MorphService(FakeEngine(), store=store)
    try:
        recent = again.recent()
        assert len(recent) == 1
        assert recent[0]["subject"] == "corgi" and recent[0]["seed"] == job.seed
        assert recent[0]["model"]["possible"] is False
        kept = again.get(recent[0]["id"])
        assert kept.png == png and kept.thumb
        # New results come after it
        newer = again.submit(Image.new("RGB", (100, 80)), params, 1)
        wait_for(again, newer.id)
        assert [r["id"] for r in again.recent()] == [newer.id, recent[0]["id"]]
    finally:
        again.stop()
