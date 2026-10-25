import torch

from rvc_inference.pipeline import RVCPipeline


TGT_SR = 48000
CUDA_WINDOW = {"x_pad": 3, "x_query": 10, "x_center": 60, "x_max": 65}
CPU_WINDOW = {"x_pad": 1, "x_query": 6, "x_center": 38, "x_max": 41}


class _Voice:
    voice_if_f0 = 0
    voice_version = "v2"
    voice_n_spk = 1
    voice_path = "fake.pth"


class _FakePipeline(RVCPipeline):
    """Skips hubert/vocoder and returns an upsampled copy of the input window."""

    def vc(self, hubert, net_g, sid_t, audio0, pitch, pitchf, index, index_rate, version, protect, device):
        return torch.ones(int(audio0.shape[0] * self.tgt_sr / self.sr), dtype=torch.float32)


def _convert(seconds, window, progress=None):
    pipe = _FakePipeline(TGT_SR, **window)
    samples = int(16000 * seconds)
    wave = 0.1 * torch.sin(2 * torch.pi * 220 * torch.arange(samples, dtype=torch.float32) / 16000)
    out, out_sr = pipe.convert(
        None, _Voice(), torch.tensor([[0]]), None, None, 0.0, "v2", wave,
        0, 0, 0.0, 3, 1.0, 0, lambda w, a, b: w, torch.device("cpu"), progress,
    )
    return out, out_sr


def main():
    calls = {}
    for seconds in (0.8, 2.0, 4.0):
        for tag, window in (("cuda", CUDA_WINDOW), ("cpu", CPU_WINDOW)):
            log = []
            out, sr = _convert(seconds, window, lambda done, total: log.append((done, total)))
            expected = int(seconds * TGT_SR)
            error = abs(out.numel() - expected)
            assert sr == TGT_SR, (seconds, tag, sr)
            assert out.dim() == 1 and torch.isfinite(out).all(), (seconds, tag)
            assert error <= 0.05 * TGT_SR, (seconds, tag, out.numel(), expected)
            assert log == [(0, 1), (1, 1)], (seconds, tag, log)
            calls[(seconds, tag)] = out.numel()

    # a long clip that splits reports progress 0..total
    pipe = _FakePipeline(TGT_SR, **CUDA_WINDOW)
    pipe.split_points = lambda audio: [1040000]
    samples = 16000 * 70
    wave = 0.1 * torch.sin(2 * torch.pi * 220 * torch.arange(samples, dtype=torch.float32) / 16000)
    log = []
    out, _ = pipe.convert(
        None, _Voice(), torch.tensor([[0]]), None, None, 0.0, "v2", wave,
        0, 0, 0.0, 3, 1.0, 0, lambda w, a, b: w, torch.device("cpu"),
        lambda done, total: log.append((done, total)),
    )
    assert log == [(0, 2), (1, 2), (2, 2)], log
    assert abs(out.numel() - samples * TGT_SR // 16000) <= 0.05 * TGT_SR, out.numel()
    print("PASS: short audio converts and reports progress", calls)


if __name__ == "__main__":
    main()
