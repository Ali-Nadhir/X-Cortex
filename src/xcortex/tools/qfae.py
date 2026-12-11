"""Offline, vision-only QFAE chest inference.

Checkpoint layout and scoring follow the authors' chest configuration and
architecture at QFAE commit de53de48f44b878a39ee0b883fb7f52b5746c7d8
(https://github.com/emirhanbayar/QFAE). The query attention layout matches
ZetaScale 2.7.3's MultiQueryAttention with its default causal mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.v2 import functional as vision


IMAGE_SIZE = 224
DINO = "vit_large_patch14_reg4_dinov2.lvd142m"
MAE = "vit_large_patch16_224.mae"
PATCH_SIZES = (16, 32, 56)
FEATURE_LAYERS = (11, 15, 19)
UPSTREAM_REVISION = "de53de48f44b878a39ee0b883fb7f52b5746c7d8"
SCORE_TYPE = "qfae_chest_max_feature_mean_reconstruction_error"


@dataclass(frozen=True)
class QFAEPrediction:
    native_map: np.ndarray
    aligned_map: np.ndarray
    image_score: float


def _attention(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, causal: bool = False) -> torch.Tensor:
    scale = query.shape[-1] ** -0.5
    if causal:
        logits = (query @ keys.transpose(-2, -1)) * scale
        mask = torch.ones(logits.shape[-2:], dtype=torch.bool, device=query.device).triu(1)
        return logits.masked_fill(mask, torch.finfo(logits.dtype).min).softmax(-1) @ values
    logits = (query * scale ** 0.5) @ (keys * scale ** 0.5).transpose(-2, -1)
    return logits.softmax(dim=-1, dtype=torch.float32).to(values.dtype) @ values


class _QueryAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.Wqkv = nn.Linear(width, width + 2 * self.head_width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = x.shape
        query, key, value = self.Wqkv(x).split((width, self.head_width, self.head_width), dim=-1)
        query = query.reshape(batch, tokens, self.heads, self.head_width).transpose(1, 2)
        attended = _attention(query, key.unsqueeze(1), value.unsqueeze(1), causal=True)
        return self.out_proj(attended.transpose(1, 2).reshape(batch, tokens, width))


class _CrossAttention(nn.Module):
    def __init__(self, width: int, heads: int, head_width: int = 64):
        super().__init__()
        self.heads = heads
        self.head_width = head_width
        inner = heads * head_width
        self.norm = nn.LayerNorm(width)
        self.null_kv = nn.Parameter(torch.empty(2, head_width))
        self.to_q = nn.Linear(width, inner, bias=False)
        self.to_kv = nn.Linear(width, 2 * inner, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, width, bias=False), nn.LayerNorm(width))

    def forward(self, queries: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = queries.shape
        query = self.to_q(self.norm(queries)).reshape(batch, tokens, self.heads, self.head_width).transpose(1, 2)
        key, value = self.to_kv(features).chunk(2, dim=-1)
        key = key.reshape(batch, -1, self.heads, self.head_width).transpose(1, 2)
        value = value.reshape(batch, -1, self.heads, self.head_width).transpose(1, 2)
        null_key, null_value = self.null_kv.reshape(2, 1, 1, 1, self.head_width).unbind(0)
        key = torch.cat((null_key.expand(batch, self.heads, -1, -1), key), dim=-2)
        value = torch.cat((null_value.expand(batch, self.heads, -1, -1), value), dim=-2)
        return self.to_out(_attention(query, key, value).transpose(1, 2).reshape(batch, tokens, -1))


class _JunctionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _QueryAttention(768, 8)
        self.cross_attn = _CrossAttention(768, 8)
        self.projection = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768), nn.Dropout(0.01),
        )

    def forward(self, queries: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.projection(self.cross_attn(self.attn(queries), features))


class _Junction(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, 784, 768))
        self.blocks = nn.ModuleList([_JunctionBlock()])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        queries = self.queries.expand(features.shape[0], -1, -1)
        return self.blocks[0](queries, features)


class _Encoder(nn.Module):
    def __init__(self):
        import timm

        super().__init__()
        self.model = timm.create_model(DINO, pretrained=False, patch_size=14, img_size=IMAGE_SIZE, weight_init="skip")
        self.final_projection = nn.Linear(1024, 768)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        states = self.model.forward_intermediates(
            image, indices=[-4, -2], output_fmt="NLC", return_prefix_tokens=True,
            intermediates_only=True, norm=False, stop_early=True,
        )
        # Upstream concatenates layer -2 before layer -4, including their prefix tokens.
        return self.final_projection(torch.cat([torch.cat((prefix, patches), dim=1) for patches, prefix in reversed(states)], dim=1))


class _Decoder(nn.Module):
    def __init__(self):
        from timm.models.vision_transformer import Block

        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 768))
        self.reg_tokens = nn.Parameter(torch.empty(1, 4, 768))
        self.decoder_embed = nn.Linear(768, 768)
        self.decoder_pos_embed = nn.Parameter(torch.empty(1, 784, 768), requires_grad=False)
        self.decoder_blocks = nn.Sequential(*[Block(dim=768, num_heads=12, mlp_ratio=4, qkv_bias=True) for _ in range(6)])
        self.decoder_norm = nn.LayerNorm(768)
        self.decoder_prediction = nn.Linear(768, 8 * 8 * 3)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch = tokens.shape[0]
        tokens = self.decoder_embed(tokens) + self.decoder_pos_embed
        tokens = torch.cat((self.reg_tokens.expand(batch, -1, -1), self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        patches = self.decoder_prediction(self.decoder_norm(self.decoder_blocks(tokens)))[:, 5:]
        return patches.reshape(batch, 28, 28, 8, 8, 3).permute(0, 5, 1, 3, 2, 4).reshape(batch, 3, IMAGE_SIZE, IMAGE_SIZE)


class _ChestAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([_Encoder()])
        self.junction = _Junction()
        self.decoder = _Decoder()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.junction(self.encoders[0](image)))


def _perceptual_distance(encoder: nn.Module, image: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
    joined = torch.cat((image, reconstruction), dim=0)
    features = encoder.forward_intermediates(
        joined, indices=FEATURE_LAYERS, intermediates_only=True, output_fmt="NCHW", norm=False, stop_early=True,
    )
    layers = []
    for feature in features:
        source, predicted = feature.chunk(2)
        gap = (1 - F.cosine_similarity(source, predicted, dim=1)).clamp_(0, 2)
        layers.append(F.interpolate(gap.unsqueeze(1), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[:, 0])
    return torch.stack(layers)


class QFAERuntime:
    """Load verified files from disk. Inference makes no network calls."""

    def __init__(
        self, checkpoint: Path, mae_checkpoint: Path, device: str | torch.device = "cuda",
        dino_checkpoint: Path | None = None,
    ):
        import timm
        from safetensors.torch import load_file
        from timm.models.vision_transformer import checkpoint_filter_fn

        self.device = torch.device(device)
        self.model = _ChestAutoencoder()

        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict):
            raise ValueError("QFAE checkpoint must contain its chest state dictionary")
        expected = set(self.model.state_dict())
        prefix = "encoders.0.model."
        missing_encoder = {key for key in expected.difference(state) if key.startswith(prefix)}
        if missing_encoder:
            if dino_checkpoint is None:
                raise ValueError("QFAE checkpoint lacks encoder weights. Provide the verified local DINOv2 asset.")
            dino = load_file(str(dino_checkpoint))
            for name in missing_encoder:
                state[name] = dino[name.removeprefix(prefix)]
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.to(device=self.device, dtype=torch.float32).eval()
        del state

        # MAE is part of the authors' inference score, separate from the chest
        # reconstruction checkpoint. timm remaps its kernels and positions
        # for each patch size in the published chest test config.
        mae = load_file(str(mae_checkpoint))
        self.perceptual = []
        for patch_size in PATCH_SIZES:
            encoder = timm.create_model(MAE, pretrained=False, patch_size=patch_size, img_size=IMAGE_SIZE, weight_init="skip")
            encoder.load_state_dict(checkpoint_filter_fn(mae, encoder), strict=True, assign=True)
            self.perceptual.append(encoder.to(device=self.device, dtype=torch.float32).eval())

    @torch.inference_mode()
    def infer(self, image: Image.Image) -> QFAEPrediction:
        source = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        source = vision.resize(source, [IMAGE_SIZE, IMAGE_SIZE], antialias=True)
        source = vision.normalize(vision.to_dtype(source, torch.float32, scale=True), [0.449], [0.226])
        batch = source.unsqueeze(0).to(self.device)
        reconstruction = self.model(batch)
        distances = torch.stack([_perceptual_distance(model, batch, reconstruction) for model in self.perceptual]).prod(0)
        native = distances.mean(dim=0)[0]
        image_score = float(distances.mean(dim=(-2, -1)).max().item())
        aligned = F.interpolate(native[None, None], size=(image.height, image.width), mode="bilinear", align_corners=False)
        if not torch.isfinite(aligned).all() or not np.isfinite(image_score):
            raise RuntimeError("QFAE produced a non-finite anomaly response")
        return QFAEPrediction(native.cpu().numpy().copy(), aligned[0, 0].cpu().numpy().copy(), image_score)
