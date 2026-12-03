#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export Kokoro-82M v1.1-zh (Mandarin and English, Apache-2.0) as the three
fixed-shape ONNX models KokoroTts runs, with its voices and token table.

    python scripts/kokoro_export.py OUT_DIR [--tokens 128] [--frames 512]
                                    [--voices zf_001,zm_010,af_maple]

Needs torch and the kokoro package (its misaki with the zh extra, for the
sample sentence). Kokoro turns phonemes into 24 kHz audio in three steps
with the CPU between them, each a model here:

  kokoro_text_l<L>.onnx   ids [1, L] (the phonemes' ids between two 0s, then
                          0s), tokens [1] (how many of the L are real),
                          style [1, 128] (the voice's second half)
                          -> dur [1, L] (each token's frames, before rounding),
                             d [1, L, 640], t_en [1, 512, L]: ALBERT, the
                          duration encoder and the text encoder.
  (CPU)                   frames = round(dur / speed), at least 1; d and t_en
                          repeated frame by frame: en [1, 640, F], asr
                          [1, 512, F]; F frames of 25 ms.
  kokoro_f0n_t<T>.onnx    en [1, 640, T], frames [1], style [1, 128]
                          -> f0 [1, 2T], n [1, 2T]: pitch and energy.
  (CPU)                   the harmonic source from f0 (a sine and 8
                          overtones, noise where unvoiced) and its STFT:
                          har [1, 22, 120T + 1].
  kokoro_dec_t<T>.onnx    asr [1, 512, T], f0, n [1, 2T], style [1, 128] (the
                          voice's first half), har, frames [1]
                          -> x [1, 22, 120T + 1]: the decoder and the
                          iSTFTNet generator's log magnitudes (11) and phases
                          (11, before their sine).
  (CPU)                   exp, sin and the inverse STFT (n_fft 20, hop 5):
                          600 F samples.

Every sequence is padded to its fixed length, and the graphs give the
padded positions no say: the bidirectional LSTMs take the lengths (ONNX
sequence_lens, so the backward pass starts at the last real step), the
AdaIN instance norms count only real positions (written as a masked group
norm with one channel a group), and every convolution reads zeros past the
end, as the unpadded model's padding has it.

Also writes kokoro_tokens.json (the phoneme symbols by id, "" for an
unused one), kokoro_source.npy ([1, 10]: the harmonic source's linear
layer, 9 weights and its bias), one kokoro_voice_<name>.npy per voice
([510, 256]: row k for k + 1 phonemes),
and a sample .npz per model from a real sentence (the compiler's LUT
activations need representative values). Compile each fp16 with
--plain-inputs --input-type f32 --sample <its sample>."""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "hexgrad/Kokoro-82M-v1.1-zh"
SAMPLE = "今天天气很好，我们去公园散步吧。"


# --- LSTMs over padded sequences ----------------------------------------------

_MODS = []


class _Lstm(torch.autograd.Function):
    """An ONNX LSTM with sequence_lens, the hidden state of each direction
    zero past the length. forward computes the same step by step (the
    export traces it as one node)."""

    @staticmethod
    def forward(ctx, x, lens, W, R, B, key):  # x [T, 1, I]; ONNX's W [D, 4H, I], R [D, 4H, H], B [D, 8H]
        T, D, H = x.shape[0], W.shape[0], R.shape[2]
        n = int(lens.reshape(-1)[0])
        y = torch.zeros(T, D, 1, H)
        for d in range(D):
            h, c = torch.zeros(H), torch.zeros(H)
            for s in range(n):
                t = n - 1 - s if d else s
                g = W[d] @ x[t, 0] + R[d] @ h + B[d, :4 * H] + B[d, 4 * H:]
                i, o = torch.sigmoid(g[:H]), torch.sigmoid(g[H:2 * H])
                f, cc = torch.sigmoid(g[2 * H:3 * H]), torch.tanh(g[3 * H:])
                c = f * c + i * cc
                h = o * torch.tanh(c)
                y[t, d, 0] = h
        return y

    @staticmethod
    def symbolic(g, x, lens, W, R, B, key):
        mod = _MODS[key]
        return g.op("LSTM", x, W, R, B, g.op("Cast", lens, to_i=6), hidden_size_i=mod.hidden_size,
                    direction_s="bidirectional" if mod.bidirectional else "forward", outputs=1)


def _onnx_weights(lstm):
    """torch's gate rows (i, f, g, o) as ONNX's (i, o, f, c), directions stacked."""
    H = lstm.hidden_size

    def order(w):
        return torch.cat([w[0:H], w[3 * H:4 * H], w[H:2 * H], w[2 * H:3 * H]], 0)
    sfx = [""] + (["_reverse"] if lstm.bidirectional else [])
    W = torch.stack([order(getattr(lstm, "weight_ih_l0" + s)) for s in sfx])
    R = torch.stack([order(getattr(lstm, "weight_hh_l0" + s)) for s in sfx])
    B = torch.stack([torch.cat([order(getattr(lstm, "bias_ih_l0" + s)), order(getattr(lstm, "bias_hh_l0" + s))])
                     for s in sfx])
    return W.contiguous(), R.contiguous(), B.contiguous()


def lstm_padded(mod, x, lens):
    """x [1, T, I], zero past lens -> [1, T, D H], zero past lens."""
    if mod not in _MODS:
        _MODS.append(mod)
    W, R, B = _onnx_weights(mod)
    y = _Lstm.apply(x.transpose(0, 1), lens, W, R, B, _MODS.index(mod))  # [T, D, 1, H]
    return y.permute(2, 0, 1, 3).reshape(1, x.shape[1], -1)


# --- masked normalisations and blocks -----------------------------------------

def mask(n, length):
    """[1, 1, n]: 1 at the first `length` positions."""
    return (torch.arange(n)[None, None, :] < length.reshape(1, 1, 1)).float()


def adain(mod, x, s, m, cnt):
    """AdaIN1d over the real positions only: a group norm of one channel a
    group (statistics masked), its per-channel scale and shift from the
    style. x [1, C, T] zero past the end, m [1, 1, T], cnt [1] their count."""
    C, T = x.shape[1], x.shape[2]
    h = mod.fc(s)
    gamma, beta = h[:, :C, None], h[:, C:, None]
    r = x.reshape(1, C, 1, T)
    m4 = m.reshape(1, 1, 1, T)
    mean = (r * m4).sum((2, 3), keepdim=True) / cnt
    d = r - mean
    var = ((d * m4) ** 2).sum((2, 3), keepdim=True) / cnt
    y = (d / torch.sqrt(var + mod.norm.eps)).reshape(1, C, T)
    a = mod.norm.weight[None, :, None] * (1 + gamma)
    b = mod.norm.bias[None, :, None] * (1 + gamma) + beta
    return y * a + b


def resblk(b, x, s, m, cnt, m_up=None, cnt_up=None):
    """AdainResBlk1d; with upsampling its output is at m_up's rate."""
    up = b.upsample_type != "none"
    mo, co = (m_up, cnt_up) if up else (m, cnt)
    r = b.actv(adain(b.norm1, x, s, m, cnt))
    if up:
        r = b.pool(r * m) * mo
    r = b.conv1(r * mo)
    r = b.actv(adain(b.norm2, r, s, mo, co))
    r = b.conv2(r * mo)
    sc = F.interpolate(x, scale_factor=2, mode="nearest") if up else x
    if b.learned_sc:
        sc = b.conv1x1(sc)
    return (r + sc) * (1 / math.sqrt(2)) * mo


def resblock1(b, x, s, m, cnt):
    """AdaINResBlock1 (Snake activations, dilated convolutions)."""
    for c1, c2, n1, n2, a1, a2 in zip(b.convs1, b.convs2, b.adain1, b.adain2, b.alpha1, b.alpha2):
        xt = adain(n1, x, s, m, cnt)
        xt = xt + (1 / a1) * torch.sin(a1 * xt) ** 2
        xt = c1(xt * m)
        xt = adain(n2, xt, s, m, cnt)
        xt = xt + (1 / a2) * torch.sin(a2 * xt) ** 2
        xt = c2(xt * m)
        x = (xt + x) * m
    return x


def adaln(b, x, s):
    """AdaLayerNorm over channels, x [1, L, C]."""
    h = b.fc(s)
    C = x.shape[-1]
    gamma, beta = h[:, None, :C], h[:, None, C:]
    return (1 + gamma) * F.layer_norm(x, (C,), eps=b.eps) + beta


def albert(bert, ids, keep):
    """PL-BERT (ALBERT: one layer, shared, 12 times) as transformers computes
    it, the padding keys masked by a bias on the scores, one per key."""
    cfg = bert.config
    assert cfg.num_hidden_groups == 1 and cfg.inner_group_num == 1
    e, L = bert.embeddings, ids.shape[1]
    x = e.word_embeddings(ids) + e.token_type_embeddings.weight[0] + e.position_embeddings.weight[:L]
    h = bert.encoder.embedding_hidden_mapping_in(e.LayerNorm(x))
    bias = ((keep - 1) * 30000.0)[:, None, None, :]  # [1, 1, 1, L]
    lay = bert.encoder.albert_layer_groups[0].albert_layers[0]
    at = lay.attention
    nh, hd = at.num_attention_heads, at.attention_head_size
    for _ in range(cfg.num_hidden_layers):
        q = at.query(h).view(1, L, nh, hd).transpose(1, 2)
        k = at.key(h).view(1, L, nh, hd).transpose(1, 2)
        v = at.value(h).view(1, L, nh, hd).transpose(1, 2)
        w = torch.softmax(q @ k.transpose(2, 3) * at.scaling + bias, -1)
        a = at.LayerNorm(h + at.dense((w @ v).transpose(1, 2).reshape(1, L, nh * hd)))
        h = lay.full_layer_layer_norm(lay.ffn_output(lay.activation(lay.ffn(a))) + a)
    return h


# --- the three models --------------------------------------------------------

class Text(nn.Module):
    def __init__(self, km):
        super().__init__()
        self.km = km

    def forward(self, ids, tokens, style):
        km, L = self.km, ids.shape[1]
        keep = (torch.arange(L)[None, :] < tokens.reshape(1, 1)).float()  # [1, L]
        bert = albert(km.bert, ids, keep)
        d_en = km.bert_encoder(bert)  # [1, L, 512]
        se = style[:, None, :].expand(1, L, style.shape[-1])
        k3 = keep[:, :, None]
        h = torch.cat([d_en, se], -1) * k3  # the duration encoder, [1, L, 640]
        for blk in km.predictor.text_encoder.lstms:
            if isinstance(blk, nn.LSTM):
                h = lstm_padded(blk, h, tokens)
            else:
                h = torch.cat([adaln(blk, h, style), se], -1) * k3
        d = h
        x = lstm_padded(km.predictor.lstm, d, tokens)
        dur = torch.sigmoid(km.predictor.duration_proj(x)).sum(-1) * keep  # [1, L]
        te = km.text_encoder
        kc = keep[:, None, :]
        t = te.embedding(ids).transpose(1, 2) * kc  # [1, 512, L]
        for c in te.cnn:
            t = c(t) * kc
        t_en = lstm_padded(te.lstm, t.transpose(1, 2), tokens).transpose(1, 2) * kc
        return dur, d, t_en


class F0N(nn.Module):
    def __init__(self, km):
        super().__init__()
        self.km = km

    def forward(self, en, frames, style):
        p, T = self.km.predictor, en.shape[2]
        m1, m2 = mask(T, frames), mask(2 * T, 2 * frames)
        c1, c2 = frames.float(), 2 * frames.float()
        x = lstm_padded(p.shared, en.transpose(1, 2), frames).transpose(1, 2)  # [1, 512, T]
        outs = []
        for blocks, proj in ((p.F0, p.F0_proj), (p.N, p.N_proj)):
            y = x
            for b in blocks:
                y = resblk(b, y, style, m2 if y.shape[2] == 2 * T else m1, c2 if y.shape[2] == 2 * T else c1, m2, c2)
            outs.append((proj(y) * m2)[:, 0])
        return outs[0], outs[1]


class Dec(nn.Module):
    def __init__(self, km):
        super().__init__()
        self.km = km

    def forward(self, asr, f0, n, style, har, frames):
        dec, T = self.km.decoder, asr.shape[2]
        f = frames.float()
        m1, m2, m20, m120 = mask(T, frames), mask(2 * T, 2 * frames), mask(20 * T, 20 * frames), \
            mask(120 * T + 1, 120 * frames + 1)
        c1, c2, c20, c120 = f, 2 * f, 20 * f, 120 * f + 1
        F0 = dec.F0_conv(f0[:, None] * m2) * m1
        N = dec.N_conv(n[:, None] * m2) * m1
        x = resblk(dec.encode, torch.cat([asr, F0, N], 1), style, m1, c1)
        asr_res = dec.asr_res(asr) * m1
        res = True
        for b in dec.decode:
            if res:
                x = torch.cat([x, asr_res, F0, N], 1)
            x = resblk(b, x, style, m1, c1, m2, c2)
            if b.upsample_type != "none":
                res = False
        gen = dec.generator
        nk = gen.num_kernels
        for i in range(gen.num_upsamples):
            mi, ci = (m20, c20) if i == 0 else (m120, c120)
            x = F.leaky_relu(x, negative_slope=0.1)
            xs = resblock1(gen.noise_res[i], gen.noise_convs[i](har) * mi, style, mi, ci)
            x = gen.ups[i](x * (m2 if i == 0 else m20))
            if i == gen.num_upsamples - 1:
                x = gen.reflection_pad(x)
            x = (x + xs) * mi
            acc = None
            for j in range(nk):
                r = resblock1(gen.resblocks[i * nk + j], x, style, mi, ci)
                acc = r if acc is None else acc + r
            x = acc / nk
        x = F.leaky_relu(x)
        return gen.conv_post(x * m120) * m120


# --- the CPU's part, in numpy (what KokoroTts does in C++) ---------------------

def expand(d, t_en, dur, tokens, T):
    """Rounded frames per token and d, t_en repeated over them, padded to T."""
    n = np.maximum(np.round(dur[0, :tokens]), 1).astype(np.int64)
    idx = np.repeat(np.arange(tokens), n)
    Fn = len(idx)
    assert Fn <= T, (Fn, T)
    en = np.zeros((1, d.shape[2], T), np.float32)
    en[0, :, :Fn] = d[0, idx].T
    asr = np.zeros((1, t_en.shape[1], T), np.float32)
    asr[0, :, :Fn] = t_en[0][:, idx]
    return n, Fn, en, asr


def _interp_linear(x, out_n, scale):
    """torch's F.interpolate(mode="linear", align_corners=False, scale_factor=scale)
    along the last axis."""
    n = x.shape[-1]
    src = (np.arange(out_n) + 0.5) / scale - 0.5
    src = np.maximum(src, 0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (src - i0).astype(np.float32)
    return x[..., i0] * (1 - w) + x[..., i1] * w


def harmonic_source(f0, gen_w, gen_b, rng=None):
    """The generator's source module on 2F pitch values: 9 harmonics of
    amplitude 0.1 where f0 > 10 Hz, noise (rng, or none) everywhere, merged
    by its linear layer and a tanh: [600 F] samples."""
    f0 = np.asarray(f0, np.float32).reshape(-1)
    up = 300
    k = np.arange(1, 10, dtype=np.float32)
    rad = (f0[None, :] * k[:, None] / 24000.0) % 1.0  # [9, 2F]: the upsample then the 1/300 downsample is this
    phase = np.cumsum(rad, axis=1) * 2 * np.pi
    phase = _interp_linear(phase * up, len(f0) * up, up)  # [9, 600F]
    sines = np.sin(phase) * 0.1
    uv = (np.repeat(f0, up) > 10).astype(np.float32)
    if rng is not None:
        amp = uv * 0.003 + (1 - uv) * 0.1 / 3
        sines = sines * uv + amp * rng.standard_normal(sines.shape).astype(np.float32)
    else:
        sines = sines * uv
    return np.tanh(gen_w @ sines + gen_b)[0].astype(np.float32)  # [600F]


def _window():
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(20) / 20)).astype(np.float32)


def stft(x):
    """torch.stft(n_fft 20, hop 5, win 20, hann periodic, center, reflect):
    magnitudes and phases [11, frames]."""
    p = np.pad(x, 10, mode="reflect")
    frames = 1 + (len(p) - 20) // 5
    seg = np.stack([p[5 * k:5 * k + 20] for k in range(frames)], 1) * _window()[:, None]
    z = np.fft.rfft(seg, axis=0)
    return np.abs(z).astype(np.float32), np.angle(z).astype(np.float32)


def istft(mag, phase):
    """torch.istft of mag * e^(i phase), the same STFT: 5 (frames - 1) samples."""
    z = mag * np.exp(1j * phase)
    seg = np.fft.irfft(z, n=20, axis=0) * _window()[:, None]
    frames = mag.shape[1]
    n = 20 + 5 * (frames - 1)
    y, env = np.zeros(n), np.zeros(n)
    w2 = _window() ** 2
    for k in range(frames):
        y[5 * k:5 * k + 20] += seg[:, k]
        env[5 * k:5 * k + 20] += w2
    return (y[10:n - 10] / env[10:n - 10]).astype(np.float32)


# --- export --------------------------------------------------------------------

def load(repo=REPO):
    from kokoro.model import KModel
    km = KModel(repo_id=repo).eval()
    for mod in km.modules():  # (weight norm folded: plain weights)
        if hasattr(mod, "weight_g"):
            torch.nn.utils.remove_weight_norm(mod)
    km.requires_grad_(False)  # (after: the folded weights are new parameters)
    try:
        km.bert.config._attn_implementation = "eager"
    except Exception:
        pass
    return km


def voice(name, repo=REPO):
    from huggingface_hub import hf_hub_download
    return torch.load(hf_hub_download(repo, f"voices/{name}.pt"), weights_only=True).reshape(-1, 256).numpy()


def phonemes(text):
    from misaki import zh
    return zh.ZHG2P(version="1.1")(text)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--frames", type=int, default=512)
    ap.add_argument("--voices", default="zf_001,zm_010,af_maple")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    km = load()
    L, T = a.tokens, a.frames
    vocab = km.vocab
    table = [""] * (max(vocab.values()) + 1)
    for sym, i in vocab.items():
        table[i] = sym
    with open(os.path.join(a.out, "kokoro_tokens.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False)
    lin = km.decoder.generator.m_source.l_linear
    np.save(os.path.join(a.out, "kokoro_source.npy"),
            np.concatenate([lin.weight.numpy().reshape(-1), lin.bias.numpy().reshape(-1)]).astype(np.float32)[None])
    for v in a.voices.split(","):
        np.save(os.path.join(a.out, f"kokoro_voice_{v}.npy"), voice(v).astype(np.float32))

    # the sample: a real sentence through the three models and the CPU's steps
    ps = phonemes(SAMPLE)
    ids = [i for i in (vocab.get(p) for p in ps) if i is not None]
    n_tok = len(ids) + 2
    assert n_tok <= L, (n_tok, L)
    ids_a = np.zeros((1, L), np.int64)
    ids_a[0, 1:n_tok - 1] = ids
    ref = torch.from_numpy(voice(a.voices.split(",")[0])[len(ps) - 1][None])
    s_dec, s_pre = ref[:, :128], ref[:, 128:]
    text, f0n, dec = Text(km).eval(), F0N(km).eval(), Dec(km).eval()
    tok = torch.tensor([n_tok])
    with torch.no_grad():
        dur, d, t_en = text(torch.from_numpy(ids_a), tok, s_pre)
        _, Fn, en, asr = expand(d.numpy(), t_en.numpy(), dur.numpy(), n_tok, T)
        fr = torch.tensor([Fn])
        f0, nn_ = f0n(torch.from_numpy(en), fr, s_pre)
        g = km.decoder.generator.m_source.l_linear
        src = harmonic_source(f0.numpy()[0, :2 * Fn], g.weight.numpy(), g.bias.numpy(), np.random.default_rng(0))
        mag, ph = stft(src)
        har = np.zeros((1, 22, 120 * T + 1), np.float32)
        har[0, :11, :mag.shape[1]], har[0, 11:, :mag.shape[1]] = mag, ph
        dec_in = (torch.from_numpy(asr), f0, nn_, s_dec, torch.from_numpy(har), fr)
        torch.onnx.export(text, (torch.from_numpy(ids_a), tok, s_pre), os.path.join(a.out, f"kokoro_text_l{L}.onnx"),
                          opset_version=17, input_names=["ids", "tokens", "style"], output_names=["dur", "d", "t_en"],
                          dynamo=False)
        torch.onnx.export(f0n, (torch.from_numpy(en), fr, s_pre), os.path.join(a.out, f"kokoro_f0n_t{T}.onnx"),
                          opset_version=17, input_names=["en", "frames", "style"], output_names=["f0", "n"], dynamo=False)
        torch.onnx.export(dec, dec_in, os.path.join(a.out, f"kokoro_dec_t{T}.onnx"), opset_version=17,
                          input_names=["asr", "f0", "n", "style", "har", "frames"], output_names=["x"], dynamo=False)
    f32 = lambda t: np.asarray(t, np.float32)
    np.savez(os.path.join(a.out, "text_sample.npz"), in0=f32(ids_a), in1=f32([n_tok]), in2=f32(s_pre))
    np.savez(os.path.join(a.out, "f0n_sample.npz"), in0=en, in1=f32([Fn]), in2=f32(s_pre))
    np.savez(os.path.join(a.out, "dec_sample.npz"), **{f"in{k}": f32(t) for k, t in enumerate(dec_in)})
    print("wrote", a.out, "sample:", n_tok, "tokens,", Fn, "frames")


if __name__ == "__main__":
    main()
