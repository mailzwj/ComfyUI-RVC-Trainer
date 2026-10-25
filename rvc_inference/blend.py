"""Blend two RVC voice checkpoints into a new inference payload.

Tensors are linearly interpolated in float32 and exported at fp16, matching
rvc_train's exporter so the shared loader and upstream RVC tools accept the
result. Checkpoints whose structure differs are rejected instead of producing
a silently broken voice.
"""

import os
from collections import OrderedDict

import torch


_BLEND_META = ("version", "f0", "sample rate", "speaker slots")
_SAMPLE_RATES = {"32k": 32000, "40k": 40000, "48k": 48000}


class BlendError(ValueError):
    pass


def _sample_rate(payload, name):
    value = payload.get("sr", payload["config"][-1])
    if isinstance(value, str):
        try:
            return _SAMPLE_RATES[value.lower()]
        except KeyError:
            raise BlendError("%s has an unsupported sample rate: %s" % (name, value))
    return int(value)


def load_payload(path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise BlendError("%s is not a readable RVC voice checkpoint: %s" % (os.path.basename(path), exc))
    if not isinstance(payload, dict) or "weight" not in payload or "config" not in payload:
        raise BlendError("%s is not an RVC voice checkpoint (missing weight/config)" % os.path.basename(path))
    config = payload["config"]
    if not isinstance(config, (list, tuple)) or len(config) != 18:
        raise BlendError("%s does not carry the 18-element RVC config" % os.path.basename(path))
    weight = payload["weight"]
    if not isinstance(weight, dict) or "emb_g.weight" not in weight:
        raise BlendError("%s is missing emb_g.weight" % os.path.basename(path))
    return payload


def _meta(payload, name):
    version = payload.get("version", "v1")
    if_f0 = int(payload.get("f0", 1))
    sr = _sample_rate(payload, name)
    n_spk = int(payload["weight"]["emb_g.weight"].shape[0])
    return version, if_f0, sr, n_spk


def _inference_keys(weight):
    return [key for key in weight if "enc_q" not in key]


def _normalized_config(payload, meta):
    config = list(payload["config"])
    config[-3] = meta[3]
    config[-1] = meta[2]
    return config


def blend_payloads(payload_a, payload_b, ratio):
    """Return a new payload with weights interpolated as A*(1-ratio) + B*ratio."""
    ratio = min(max(float(ratio), 0.0), 1.0)
    meta_a = _meta(payload_a, "voice A")
    meta_b = _meta(payload_b, "voice B")
    for label, value_a, value_b in zip(_BLEND_META, meta_a, meta_b):
        if value_a != value_b:
            raise BlendError(
                "voices differ in %s (%s vs %s); blend needs matching version, sample rate and speaker slots"
                % (label, value_a, value_b))

    config_a = _normalized_config(payload_a, meta_a)
    if config_a != _normalized_config(payload_b, meta_b):
        raise BlendError("voices were trained with different configs and cannot be blended")

    weight_a = payload_a["weight"]
    weight_b = payload_b["weight"]
    keys_a = _inference_keys(weight_a)
    keys_b = _inference_keys(weight_b)
    if set(keys_a) != set(keys_b):
        extra_a = sorted(set(keys_a) - set(keys_b))[:5]
        extra_b = sorted(set(keys_b) - set(keys_a))[:5]
        raise BlendError("voices have different parameters (A only: %s; B only: %s)" % (extra_a, extra_b))

    blended = OrderedDict()
    for key in keys_a:
        tensor_a = weight_a[key]
        tensor_b = weight_b[key]
        if not torch.is_tensor(tensor_a) or not torch.is_tensor(tensor_b):
            raise BlendError("parameter %s is not a tensor" % key)
        if tensor_a.shape != tensor_b.shape:
            raise BlendError(
                "parameter %s differs in shape (%s vs %s); this usually means version or sample rate mismatch"
                % (key, tuple(tensor_a.shape), tuple(tensor_b.shape)))
        if tensor_a.is_floating_point():
            value = tensor_a.float().mul(1.0 - ratio).add(tensor_b.float(), alpha=ratio)
            blended[key] = value.half()
        else:
            if not torch.equal(tensor_a, tensor_b):
                raise BlendError("integer parameter %s differs; voices cannot be blended" % key)
            blended[key] = tensor_a.clone()

    payload = OrderedDict()
    payload["weight"] = blended
    payload["config"] = config_a
    payload["info"] = "blend %.2f" % ratio
    payload["sr"] = meta_a[2]
    payload["f0"] = meta_a[1]
    payload["version"] = meta_a[0]
    return payload


def save_payload(payload, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)
