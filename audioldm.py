"""Forward pass for the 16 kHz FiLM-conditioned FMA AudioLDM checkpoints.

Parameter names follow the original Lightning state_dict. Only the encoder,
empty prompt, epsilon predictor and diffusion schedule are needed for scoring.
"""
import inspect
import math

import torch
from torch import nn
import torch.nn.functional as F

from manifold_stability import Denoiser


def _branch(state, prefix, device="cpu"):
    selected = {k[len(prefix):]: v.to(device) for k, v in state.items()
                if k.startswith(prefix)}
    if not selected:
        raise ValueError(f"Missing {prefix} in checkpoint. Expected an FMA AudioLDM .ckpt.")
    return selected


def _empty_prompt(state):
    """Build the CLAP embedding on CPU using local RoBERTa weights only."""
    from transformers import RobertaConfig, RobertaModel

    root = "cond_stage_models.0.model."
    weights = _branch(state, root + "text_branch.")
    weights.pop("embeddings.position_ids", None)
    config = RobertaConfig(vocab_size=50265, max_position_embeddings=514,
                           type_vocab_size=1, layer_norm_eps=1e-5)
    text = RobertaModel(config).eval()
    keys = text.load_state_dict(weights, strict=False)
    if keys.unexpected_keys or set(keys.missing_keys) - {"embeddings.position_ids"}:
        raise ValueError(f"Incompatible CLAP text weights: {keys}")
    proj = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 512)).eval()
    proj.load_state_dict(_branch(state, root + "text_projection."))
    tokens = torch.ones(2, 512, dtype=torch.long)
    tokens[:, 0], tokens[:, 1] = 0, 2  # <s>, </s>, then padding
    vec = text(input_ids=tokens, attention_mask=(tokens != 1).long()).pooler_output
    return F.normalize(proj(vec), dim=-1)[:1].contiguous()


class Layers:
    """Functional operations over frozen checkpoint tensors."""

    def __init__(self, weights):
        self.w = weights

    def conv(self, x, key, stride=1, pad=None):
        kernel = self.w[key + ".weight"]
        if pad is None:
            pad = kernel.shape[-1] // 2
        return F.conv2d(x, kernel, self.w[key + ".bias"], stride, pad)

    def linear(self, x, key):
        return F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

    def group(self, x, key, eps=1e-6):
        return F.group_norm(x, 32, self.w[key + ".weight"], self.w[key + ".bias"], eps)

    def layer(self, x, key):
        return F.layer_norm(x, (x.shape[-1],), self.w[key + ".weight"], self.w[key + ".bias"])


class Encoder(Layers):
    """Waveform to the first eight channels of the quantized VAE moments."""

    def __init__(self, state, device):
        from librosa.filters import mel

        weights = _branch(state, "first_stage_model.encoder.", device)
        quant = _branch(state, "first_stage_model.quant_conv.", device)
        weights.update({"quant." + k: v for k, v in quant.items()})
        super().__init__(weights)
        basis = mel(sr=16000, n_fft=1024, n_mels=64, fmin=0, fmax=8000)
        self.basis = torch.from_numpy(basis).float().to(device)
        self.window = torch.hann_window(1024).to(device)

    def activate(self, x, key):
        x = self.group(x, key)
        return x * torch.sigmoid(x)

    def residual(self, x, key):
        h = self.conv(self.activate(x, key + ".norm1"), key + ".conv1")
        h = self.conv(self.activate(h, key + ".norm2"), key + ".conv2")
        if h.size(1) != x.size(1):
            x = self.conv(x, key + ".nin_shortcut")
        return x + h

    def attention(self, x):
        h = self.group(x, "mid.attn_1.norm")
        q, k, v = [self.conv(h, "mid.attn_1." + name).flatten(2) for name in "qkv"]
        energy = torch.bmm(q.transpose(1, 2).contiguous(), k) * (x.size(1) ** -0.5)
        probs = energy.softmax(-1).transpose(1, 2).contiguous()
        out = torch.bmm(v, probs).reshape_as(x)
        return x + self.conv(out, "mid.attn_1.proj_out")

    def __call__(self, waveform):
        padded = F.pad(waveform, (432, 432), mode="reflect")
        stft = torch.stft(padded, 1024, hop_length=160, win_length=1024,
                          window=self.window, center=False, return_complex=True)
        mel = (self.basis @ stft.abs()).clamp_min(1e-5).log()
        x = self.conv(mel.transpose(1, 2)[:, :1024].unsqueeze(1).contiguous(), "conv_in")
        for level in range(3):
            for block in range(2):
                x = self.residual(x, f"down.{level}.block.{block}")
            if level < 2:
                x = self.conv(F.pad(x, (0, 1, 0, 1)), f"down.{level}.downsample.conv", 2, 0)
        x = self.residual(x, "mid.block_1")
        x = self.residual(self.attention(x), "mid.block_2")
        moments = self.conv(self.activate(x, "norm_out"), "conv_out")
        return self.conv(moments, "quant")[:, :8].contiguous()


class EpsilonPredictor(Layers):
    """AudioLDM U-Net with empty-text FiLM, 32 channels per attention head."""

    def __init__(self, state, prompt, device):
        super().__init__(_branch(state, "model.diffusion_model.", device))
        self.prompt = prompt.to(device)
        self.freq = torch.exp(-math.log(10000) * torch.arange(64).float() / 64).to(device)
        if self.w["input_blocks.0.0.weight"].shape != (128, 8, 3, 3):
            raise ValueError("This implementation requires the FMA 8-channel latent U-Net.")

    def norm32(self, x, key):
        return self.group(x.float(), key, eps=1e-5).to(x.dtype)

    def residual(self, x, emb, key):
        h = self.conv(F.silu(self.norm32(x, key + ".in_layers.0")), key + ".in_layers.2")
        bias = self.linear(F.silu(emb), key + ".emb_layers.1")
        h = h + bias.to(h.dtype)[:, :, None, None]
        h = self.conv(F.silu(self.norm32(h, key + ".out_layers.0")), key + ".out_layers.3")
        if x.size(1) != h.size(1):
            x = self.conv(x, key + ".skip_connection")
        return x + h

    def attention(self, x, key):
        batch, length, channels = x.shape
        heads = channels // 32

        def project(name):
            h = self.linear(x, key + ".to_" + name)
            return h.view(batch, length, heads, 32).transpose(1, 2).reshape(-1, length, 32)

        q, k, v = map(project, "qkv")
        sim = torch.einsum("bld,bmd->blm", q, k) * (32 ** -0.5)
        h = torch.einsum("blm,bmd->bld", sim.softmax(-1), v)
        out = h.view(batch, heads, length, 32).transpose(1, 2).reshape_as(x)
        return self.linear(out, key + ".to_out.0")

    def spatial(self, x, key):
        h = self.conv(self.group(x, key + ".norm"), key + ".proj_in")
        h = h.flatten(2).transpose(1, 2)
        base = key + ".transformer_blocks.0"
        for i in (1, 2):
            norm = self.layer(h, f"{base}.norm{i}")
            h = self.attention(norm, f"{base}.attn{i}") + h
        ff = self.linear(self.layer(h, base + ".norm3"), base + ".ff.net.0.proj")
        value, gate = ff.chunk(2, -1)
        h = self.linear(value * F.gelu(gate), base + ".ff.net.2") + h
        return self.conv(h.transpose(1, 2).reshape_as(x), key + ".proj_out") + x

    def __call__(self, x, times):
        phase = times.float()[:, None] * self.freq
        trig = torch.cat((phase.cos(), phase.sin()), dim=-1)
        time = self.linear(F.silu(self.linear(trig, "time_embed.0")), "time_embed.2")
        film = self.linear(self.prompt.expand(len(x), -1), "film_emb")
        emb = torch.cat((time, film), dim=-1)
        h = self.conv(x, "input_blocks.0.0")
        skips = [h]
        for i in range(1, 12):
            key = f"input_blocks.{i}"
            if i % 3 == 0:
                h = self.conv(h, key + ".0.op", stride=2)
            else:
                h = self.residual(h, emb, key + ".0")
                if i > 3:
                    h = self.spatial(h, key + ".1")
            skips.append(h)
        h = self.residual(h, emb, "middle_block.0")
        h = self.spatial(h, "middle_block.1")
        h = self.residual(h, emb, "middle_block.2")
        for i in range(12):
            key = f"output_blocks.{i}"
            h = self.residual(torch.cat((h, skips.pop()), dim=1), emb, key + ".0")
            if i < 9:
                h = self.spatial(h, key + ".1")
                if i % 3 == 2:
                    h = self.conv(F.interpolate(h, scale_factor=2, mode="nearest"), key + ".2.conv")
        return self.conv(F.silu(self.norm32(h.to(x.dtype), "out.0")), "out.2")


@torch.inference_mode()
def load_audioldm(path, device):
    kwargs = {"mmap": True} if "mmap" in inspect.signature(torch.load).parameters else {}
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, **kwargs)
    step = checkpoint.get("global_step")
    state = checkpoint.get("state_dict", checkpoint)
    del checkpoint
    prompt = _empty_prompt(state)
    network = EpsilonPredictor(state, prompt, device)
    encoder = Encoder(state, device)
    denoiser = Denoiser(network, state["alphas_cumprod"], float(state["scale_factor"]))
    return denoiser, encoder, step
