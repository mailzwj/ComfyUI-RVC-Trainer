import os
import tempfile
from collections import OrderedDict

import torch

from rvc_inference.blend import BlendError, blend_payloads, load_payload, save_payload


CONFIG = [
    513, 32, 192, 192, 192, 2, 6, 3, 0.0, "1",
    [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    [10, 10, 2, 2], 512, [16, 16, 4, 4], 2, 256, 48000,
]


def _payload(value, enc_q=False):
    weight = OrderedDict()
    weight["emb_g.weight"] = torch.full((2, 4), float(value))
    weight["dec.conv_pre.weight"] = torch.full((3, 3), float(value), dtype=torch.float16)
    weight["int_counter"] = torch.tensor([7], dtype=torch.int64)
    if enc_q:
        weight["enc_q.weight"] = torch.full((2, 2), 99.0)
    return {"weight": weight, "config": list(CONFIG), "version": "v2", "f0": 1, "sr": 48000, "info": "x"}


def _expect_error(fn, needle):
    try:
        fn()
    except BlendError as exc:
        assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError("expected BlendError containing %r" % needle)


def main():
    a, b = _payload(1), _payload(3)

    blended = blend_payloads(a, b, 0.25)
    emb = blended["weight"]["emb_g.weight"]
    assert emb.dtype == torch.float16 and torch.allclose(emb, torch.full((2, 4), 1.5, dtype=torch.float16)), emb
    assert blended["weight"]["dec.conv_pre.weight"].dtype == torch.float16
    assert torch.equal(blended["weight"]["int_counter"], torch.tensor([7], dtype=torch.int64))
    assert blended["version"] == "v2" and blended["f0"] == 1 and blended["sr"] == 48000
    assert "enc_q.weight" not in blended["weight"]
    assert blended["info"] == "blend 0.25"

    assert torch.allclose(blend_payloads(a, b, -1)["weight"]["emb_g.weight"], torch.full((2, 4), 1.0, dtype=torch.float16))
    assert torch.allclose(blend_payloads(a, b, 2)["weight"]["emb_g.weight"], torch.full((2, 4), 3.0, dtype=torch.float16))

    with_enc_q = _payload(5, enc_q=True)
    assert "enc_q.weight" not in blend_payloads(a, with_enc_q, 0.5)["weight"]

    _expect_error(lambda: blend_payloads(a, {**_payload(3), "version": "v1"}, 0.5), "version")
    other_sr = _payload(3)
    other_sr["sr"] = 32000
    other_sr["config"] = list(CONFIG)
    other_sr["config"][-1] = 32000
    _expect_error(lambda: blend_payloads(a, other_sr, 0.5), "sample rate")

    other_spk = _payload(3)
    other_spk["weight"]["emb_g.weight"] = torch.full((3, 4), 3.0)
    _expect_error(lambda: blend_payloads(a, other_spk, 0.5), "speaker slots")

    other_config = _payload(3)
    other_config["config"] = list(CONFIG)
    other_config["config"][2] = 128
    _expect_error(lambda: blend_payloads(a, other_config, 0.5), "config")

    other_shape = _payload(3)
    other_shape["weight"]["dec.conv_pre.weight"] = torch.full((4, 4), 3.0, dtype=torch.float16)
    _expect_error(lambda: blend_payloads(a, other_shape, 0.5), "shape")

    other_int = _payload(3)
    other_int["weight"]["int_counter"] = torch.tensor([8], dtype=torch.int64)
    _expect_error(lambda: blend_payloads(a, other_int, 0.5), "integer parameter")

    other_keys = _payload(3)
    del other_keys["weight"]["int_counter"]
    _expect_error(lambda: blend_payloads(a, other_keys, 0.5), "different parameters")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out", "blended.pth")
        save_payload(blended, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["info"] == "blend 0.25" and saved["config"] == CONFIG
        assert saved["weight"]["emb_g.weight"].dtype == torch.float16
        assert load_payload(path)["weight"]["emb_g.weight"].shape == (2, 4)

        bad = os.path.join(tmp, "bad.pth")
        torch.save({"foo": torch.zeros(1)}, bad)
        _expect_error(lambda: load_payload(bad), "not an RVC voice checkpoint")
        _expect_error(lambda: load_payload(os.path.join(tmp, "missing.pth")), "not a readable")

    print("PASS: voice blend validates and interpolates payloads")


if __name__ == "__main__":
    main()
