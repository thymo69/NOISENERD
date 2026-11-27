"""Export the HTDemucs network (without STFT / iSTFT) to ONNX for NoiseNerd.

Usage:
    python export_htdemucs.py <955717e8-8726e21a.th | --random> <out.onnx> [testvec.npz]

The app does the STFT and iSTFT itself. The ONNX graph takes
  mag: [1, 4, 2048, T]  complex-as-channels spectrogram of the mix
  mix: [1, 2, L]        the mix waveform
and returns
  spec: [1, S, 4, 2048, T]  source spectrograms (complex as channels)
  wave: [1, S, 2, L]        time-branch output
The final source is iSTFT(spec) + wave.
"""
import sys

import numpy as np
import torch
from demucs.htdemucs import HTDemucs


class Core(torch.nn.Module):
    def __init__(self, m: HTDemucs):
        super().__init__()
        self.m = m

    def forward(self, mag, mix):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1])
        xt = xt * stdt[:, None] + meant[:, None]
        return x, xt


def load(path):
    if path == "--random":
        torch.manual_seed(0)
        return HTDemucs(sources=["drums", "bass", "other", "vocals"], segment=7.8)
    from demucs.states import load_model
    pkg = torch.load(path, map_location="cpu", weights_only=False)
    return load_model(pkg)


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    src, out = sys.argv[1], sys.argv[2]
    m = load(src).eval()
    assert m.cac and m.nfft == 4096 and m.hop_length == 1024, "unexpected model config"
    L = int(m.segment * m.samplerate)
    print("sources", m.sources, "segment", float(m.segment), "samples", L)
    mix = torch.randn(1, 2, L) * 0.1
    z = m._spec(mix)
    mag = m._magnitude(z)
    core = Core(m).eval()
    with torch.no_grad():
        spec, wave = core(mag, mix)
        full = m(mix)
    # Check that Core + iSTFT equals the original model.
    S = len(m.sources)
    zout = m._mask(z, spec)
    rebuilt = m._ispec(zout, L) + wave
    print("max diff vs original forward:", (rebuilt - full).abs().max().item())
    torch.onnx.export(core, (mag, mix), out, input_names=["mag", "mix"],
                      output_names=["spec", "wave"], opset_version=17, dynamo=False)
    print("wrote", out)
    if len(sys.argv) > 3:
        # Test vectors for the Rust side: a short random mix and torch results.
        np.savez(sys.argv[3], mix=mix.numpy(), mag=mag.numpy(), spec=spec.numpy(),
                 wave=wave.numpy(), full=full.numpy(),
                 sources=np.array(m.sources), segment_samples=np.array(L))


if __name__ == "__main__":
    with torch.no_grad():
        main()
