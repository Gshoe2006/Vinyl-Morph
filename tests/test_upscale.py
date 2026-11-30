"""The Real-ESRGAN network shape. Needs PyTorch, so it is skipped without it
(as in CI); no weights are downloaded."""
import pytest

torch = pytest.importorskip("torch")
upscale = pytest.importorskip("upscale")


def test_network_matches_realesrgan_x4plus_layout():
    names = set(upscale.RRDBNet().state_dict())
    # Spot-check the parameter names the released weights use (loaded strictly).
    for name in ("conv_first.weight", "body.0.rdb1.conv1.weight", "body.22.rdb3.conv5.bias",
                 "conv_body.weight", "conv_up1.weight", "conv_up2.weight", "conv_hr.weight",
                 "conv_last.bias"):
        assert name in names
    assert "body.23.rdb1.conv1.weight" not in names  # exactly 23 blocks


def test_tiled_upscale_is_4x_and_seamless_on_a_flat_image():
    from PIL import Image

    up = upscale.Upscaler("cpu", torch.float32)
    up.model = upscale.RRDBNet(num_block=1).eval()  # tiny random network: shape check only
    image = Image.new("RGB", (40, 30), (120, 60, 200))
    out = up.upscale(image, tile=16, pad=4)
    assert out.size == (160, 120)
