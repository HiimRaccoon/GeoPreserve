"""Experimental Phase 5 Round 10.0:
SOLO Light Source Detection & Geographic Permission Feasibility Study.

Strictly isolated experimental module:
- Does NOT modify core GeoCERA pipeline, configs/base.json, configs/r42.json,
  Hard Keep / K / L / R permissions, or any historical Round 1-9.1 artifacts.
- Implements an exact PyTorch transcription of SOLO's MMSegmentation 1.x
  SegFormer MiT-B5 (MixVisionTransformer + SegformerHead + slide_inference)
  that loads the authors' official pretrained checkpoint
  `segformer_mit-b5_8xb1-160k_light-1024x1024-iter_128000.pth` with
  ZERO missing keys and ZERO unexpected keys (`strict=True`).

Attribution & License Notice:
- SOLO ("Sun Off, Lights On", WACV 2025, arXiv:2407.20336, ETH Zurich):
  https://github.com/ktzevel/SOLO
- `light-source-segmentation` is derived from OpenMMLab MMSegmentation 1.x
  (Apache License 2.0). This module re-implements the inference forward pass
  in standalone PyTorch strictly to match the official checkpoint and config
  without modifying GeoCERA's locked Python environment.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import types
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from geocera.artifacts import atomic_write, canonical_bytes, digest
from geocera.generation.color import linear
from geocera.generation.policy import INPAINT, KEEP, LIGHT

R10_0_ALGORITHM_VERSION = "round10.0-solo-feasibility-v1"

# Official SOLO LightDataset classes (verified from ckpt['meta']['dataset_meta'],
# light-source-segmentation/mmseg/datasets/light.py, and tools/infer.py).
SOLO_CLASSES: tuple[dict[str, Any], ...] = (
    {"pred_id": 0, "new_id": 0, "name": "unlabeled", "is_light_source": False, "color_rgb": (0, 0, 0)},
    {"pred_id": 1, "new_id": 1, "name": "window_building", "is_light_source": True, "color_rgb": (255, 215, 0)},
    {"pred_id": 2, "new_id": 2, "name": "window_parked", "is_light_source": True, "color_rgb": (255, 127, 0)},
    {"pred_id": 3, "new_id": 3, "name": "window_transport", "is_light_source": True, "color_rgb": (204, 153, 0)},
    {"pred_id": 4, "new_id": 4, "name": "traffic_light", "is_light_source": True, "color_rgb": (255, 48, 48)},
    {"pred_id": 5, "new_id": 5, "name": "street_light", "is_light_source": True, "color_rgb": (0, 229, 255)},
    {"pred_id": 6, "new_id": 9, "name": "front_light", "is_light_source": True, "color_rgb": (57, 255, 20)},
    {"pred_id": 7, "new_id": 10, "name": "rear_light", "is_light_source": True, "color_rgb": (255, 0, 170)},
    {"pred_id": 8, "new_id": 11, "name": "advertisement", "is_light_source": True, "color_rgb": (168, 85, 247)},
    {"pred_id": 9, "new_id": 13, "name": "clock_inferred", "is_light_source": True, "color_rgb": (152, 251, 152)},
)

SOLO_PRED_TO_NEW: dict[int, int] = {c["pred_id"]: c["new_id"] for c in SOLO_CLASSES}
SOLO_PRED_TO_NAME: dict[int, str] = {c["pred_id"]: c["name"] for c in SOLO_CLASSES}
SOLO_LIGHT_PRED_IDS: tuple[int, ...] = tuple(c["pred_id"] for c in SOLO_CLASSES if c["is_light_source"])

DEFAULT_MEAN_RGB = (123.675, 116.28, 103.53)
DEFAULT_STD_RGB = (58.395, 57.12, 57.375)
DEFAULT_RESIZE_SCALE_WH = (1920, 1080)
DEFAULT_CROP_SIZE_HW = (1024, 1024)
DEFAULT_STRIDE_HW = (768, 768)

# ---------------------------------------------------------------------------
# 1. Config & Safe Checkpoint Unpickling (zero mmengine/mmcv dependency)
# ---------------------------------------------------------------------------


def load_round10_0_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("experiment_id") != "phase5-refinement-round10-0":
        raise ValueError(f"Unexpected Round 10.0 config experiment_id: {cfg.get('experiment_id')}")
    if cfg.get("slots") != [f"D{i:02d}" for i in range(1, 11)]:
        raise ValueError(f"Round 10.0 must use locked D01-D10 slots, got {cfg.get('slots')}")
    return cfg


class _MmDummyMeta(type):
    def __getattr__(cls, _attr: str) -> Any:
        return _MmDummyObj


class _MmDummyObj(metaclass=_MmDummyMeta):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        self._state = state

    def __getattr__(self, _attr: str) -> Any:
        return _MmDummyObj


class _SafeMmUnpickler(pickle.Unpickler):
    """Safely unpickles MMEngine checkpoint metadata without requiring mmengine installed."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("mmengine", "mmcv", "mmseg")):
            return type(f"{module}.{name}", (_MmDummyObj,), {})
        return super().find_class(module, name)


def _safe_pickle_module() -> types.ModuleType:
    mod = types.ModuleType("solo_safe_pickle")
    mod.Unpickler = _SafeMmUnpickler  # type: ignore[attr-defined]
    mod.load = pickle.load  # type: ignore[attr-defined]
    mod.loads = pickle.loads  # type: ignore[attr-defined]
    mod.UnpicklingError = pickle.UnpicklingError  # type: ignore[attr-defined]
    return mod


def load_solo_checkpoint_dict(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load an MMEngine/MMSeg checkpoint cleanly on CPU without mmengine installed."""
    return torch.load(
        Path(checkpoint_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_safe_pickle_module(),
    )


def map_pred_id_to_new_id(pred_mask: np.ndarray) -> np.ndarray:
    """Official SOLO `tools/infer.py` `pred2new` semantic ID remapping (non-mutating copy)."""
    out = np.zeros_like(pred_mask, dtype=np.uint8)
    for pred_id, new_id in SOLO_PRED_TO_NEW.items():
        out[pred_mask == pred_id] = new_id
    return out


# ---------------------------------------------------------------------------
# 2. Exact SOLO SegFormer MiT-B5 Architecture (MMSeg 1.x key-for-key match)
# ---------------------------------------------------------------------------


def _nchw_to_nlc(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2).contiguous()


def _nlc_to_nchw(x: torch.Tensor, hw_shape: tuple[int, int]) -> torch.Tensor:
    h, w = hw_shape
    b, _, c = x.shape
    return x.transpose(1, 2).reshape(b, c, h, w).contiguous()


class _SoloPatchEmbed(nn.Module):
    """Exact match to `mmseg/models/utils/embed.py:PatchEmbed` with integer padding."""

    def __init__(self, in_channels: int, embed_dims: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        )
        self.norm = nn.LayerNorm(embed_dims, eps=1e-6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.projection(x)
        hw_shape = (int(x.shape[2]), int(x.shape[3]))
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, hw_shape


class _SoloEfficientMultiheadAttention(nn.Module):
    """Exact match to `mmseg/models/backbones/mit.py:EfficientMultiheadAttention`."""

    def __init__(self, embed_dims: int, num_heads: int, sr_ratio: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        # Matches mmcv.cnn.bricks.transformer.MultiheadAttention (self.attn = nn.MultiheadAttention)
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0, bias=qkv_bias, batch_first=False)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(embed_dims, embed_dims, kernel_size=sr_ratio, stride=sr_ratio, bias=True)
            self.norm = nn.LayerNorm(embed_dims, eps=1e-6)

    def forward(self, x: torch.Tensor, hw_shape: tuple[int, int], identity: torch.Tensor | None = None) -> torch.Tensor:
        x_q = x
        if self.sr_ratio > 1:
            x_kv = _nlc_to_nchw(x, hw_shape)
            x_kv = self.sr(x_kv)
            x_kv = _nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x
        if identity is None:
            identity = x_q
        out = self.attn(
            query=x_q.transpose(0, 1),
            key=x_kv.transpose(0, 1),
            value=x_kv.transpose(0, 1),
            need_weights=False,
        )[0].transpose(0, 1)
        return identity + out


class _SoloMixFFN(nn.Module):
    """Exact match to `mmseg/models/backbones/mit.py:MixFFN`."""

    def __init__(self, embed_dims: int, feedforward_channels: int) -> None:
        super().__init__()
        fc1 = nn.Conv2d(embed_dims, feedforward_channels, kernel_size=1, stride=1, bias=True)
        pe_conv = nn.Conv2d(
            feedforward_channels,
            feedforward_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=feedforward_channels,
            bias=True,
        )
        act = nn.GELU()
        drop1 = nn.Dropout(0.0)
        fc2 = nn.Conv2d(feedforward_channels, embed_dims, kernel_size=1, stride=1, bias=True)
        drop2 = nn.Dropout(0.0)
        # Indices match checkpoint keys: 0=fc1, 1=pe_conv, 2=GELU, 3=drop, 4=fc2, 5=drop
        self.layers = nn.Sequential(fc1, pe_conv, act, drop1, fc2, drop2)

    def forward(self, x: torch.Tensor, hw_shape: tuple[int, int], identity: torch.Tensor | None = None) -> torch.Tensor:
        out = _nlc_to_nchw(x, hw_shape)
        out = self.layers(out)
        out = _nchw_to_nlc(out)
        if identity is None:
            identity = x
        return identity + out


class _SoloTransformerEncoderLayer(nn.Module):
    """Exact match to `mmseg/models/backbones/mit.py:TransformerEncoderLayer`."""

    def __init__(self, embed_dims: int, num_heads: int, feedforward_channels: int, sr_ratio: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims, eps=1e-6)
        self.attn = _SoloEfficientMultiheadAttention(embed_dims, num_heads, sr_ratio=sr_ratio, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(embed_dims, eps=1e-6)
        self.ffn = _SoloMixFFN(embed_dims, feedforward_channels)

    def forward(self, x: torch.Tensor, hw_shape: tuple[int, int]) -> torch.Tensor:
        x = self.attn(self.norm1(x), hw_shape, identity=x)
        x = self.ffn(self.norm2(x), hw_shape, identity=x)
        return x


class SoloMixVisionTransformer(nn.Module):
    """Exact match to `mmseg/models/backbones/mit.py:MixVisionTransformer` (MiT-B5)."""

    def __init__(
        self,
        in_channels: int = 3,
        embed_dims: int = 64,
        num_layers: tuple[int, ...] = (3, 6, 40, 3),
        num_heads: tuple[int, ...] = (1, 2, 5, 8),
        patch_sizes: tuple[int, ...] = (7, 3, 3, 3),
        strides: tuple[int, ...] = (4, 2, 2, 2),
        sr_ratios: tuple[int, ...] = (8, 4, 2, 1),
        mlp_ratio: int = 4,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        cur_in = in_channels
        for i, n_blocks in enumerate(num_layers):
            dim_i = embed_dims * num_heads[i]
            patch_embed = _SoloPatchEmbed(
                in_channels=cur_in,
                embed_dims=dim_i,
                kernel_size=patch_sizes[i],
                stride=strides[i],
                padding=patch_sizes[i] // 2,
            )
            blocks = nn.ModuleList([
                _SoloTransformerEncoderLayer(
                    embed_dims=dim_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * dim_i,
                    sr_ratio=sr_ratios[i],
                    qkv_bias=qkv_bias,
                )
                for _ in range(n_blocks)
            ])
            norm = nn.LayerNorm(dim_i, eps=1e-6)
            self.layers.append(nn.ModuleList([patch_embed, blocks, norm]))
            cur_in = dim_i

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs: list[torch.Tensor] = []
        for stage in self.layers:
            patch_embed, blocks, norm = stage[0], stage[1], stage[2]
            x, hw_shape = patch_embed(x)
            for block in blocks:
                x = block(x, hw_shape)
            x = norm(x)
            x = _nlc_to_nchw(x, hw_shape)
            outs.append(x)
        return outs


class _SoloConvBNReLU(nn.Module):
    """Exact match to `mmcv.cnn.ConvModule(kernel_size=1, norm_cfg=SyncBN, act_cfg=ReLU)`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.bn(self.conv(x)))


class SoloSegformerHead(nn.Module):
    """Exact match to `mmseg/models/decode_heads/segformer_head.py:SegformerHead`."""

    def __init__(
        self,
        in_channels: tuple[int, ...] = (64, 128, 320, 512),
        channels: int = 256,
        num_classes: int = 13,
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        self.align_corners = align_corners
        self.num_classes = num_classes
        self.convs = nn.ModuleList([_SoloConvBNReLU(c, channels) for c in in_channels])
        self.fusion_conv = _SoloConvBNReLU(channels * len(in_channels), channels)
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        target_hw = inputs[0].shape[2:]
        outs = [
            F.interpolate(conv(feat), size=target_hw, mode="bilinear", align_corners=self.align_corners)
            for feat, conv in zip(inputs, self.convs, strict=True)
        ]
        fused = self.fusion_conv(torch.cat(outs, dim=1))
        return self.conv_seg(fused)


class SoloSegFormerSegmentor(nn.Module):
    """Exact match to SOLO `EncoderDecoder(MixVisionTransformer, SegformerHead)`."""

    def __init__(
        self,
        embed_dims: int = 64,
        num_layers: tuple[int, ...] = (3, 6, 40, 3),
        num_heads: tuple[int, ...] = (1, 2, 5, 8),
        patch_sizes: tuple[int, ...] = (7, 3, 3, 3),
        strides: tuple[int, ...] = (4, 2, 2, 2),
        sr_ratios: tuple[int, ...] = (8, 4, 2, 1),
        in_channels: tuple[int, ...] = (64, 128, 320, 512),
        channels: int = 256,
        num_classes: int = 13,
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.backbone = SoloMixVisionTransformer(
            in_channels=3,
            embed_dims=embed_dims,
            num_layers=num_layers,
            num_heads=num_heads,
            patch_sizes=patch_sizes,
            strides=strides,
            sr_ratios=sr_ratios,
        )
        self.decode_head = SoloSegformerHead(
            in_channels=in_channels,
            channels=channels,
            num_classes=num_classes,
            align_corners=align_corners,
        )

    def encode_decode(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        logits = self.decode_head(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)

    def slide_inference(
        self,
        inputs: torch.Tensor,
        crop_size_hw: tuple[int, int] = DEFAULT_CROP_SIZE_HW,
        stride_hw: tuple[int, int] = DEFAULT_STRIDE_HW,
    ) -> torch.Tensor:
        """Exact match to `EncoderDecoder.slide_inference` in `mmseg/models/segmentors/encoder_decoder.py`."""
        h_stride, w_stride = stride_hw
        h_crop, w_crop = crop_size_hw
        batch_size, _, h_img, w_img = inputs.shape
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = inputs.new_zeros((batch_size, self.num_classes, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = inputs[:, :, y1:y2, x1:x2]
                crop_seg_logit = self.encode_decode(crop_img)
                preds += F.pad(
                    crop_seg_logit,
                    (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)),
                )
                count_mat[:, :, y1:y2, x1:x2] += 1
        if int((count_mat == 0).sum().item()) != 0:
            raise RuntimeError("Uncovered pixels in slide_inference")
        return preds / count_mat


def load_solo_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    expected_sha256: str | None = None,
) -> tuple[SoloSegFormerSegmentor, dict[str, Any]]:
    """Instantiate official SOLO SegFormer MiT-B5 and load checkpoint with strict key verification."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"SOLO checkpoint not found: {path}")

    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"SOLO checkpoint SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}")

    ckpt = load_solo_checkpoint_dict(path)
    state_dict = ckpt["state_dict"]
    num_classes = int(state_dict["decode_head.conv_seg.weight"].shape[0])

    model = SoloSegFormerSegmentor(num_classes=num_classes)
    incompatible = model.load_state_dict(state_dict, strict=True)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(f"SOLO state_dict mismatch: missing={missing}, unexpected={unexpected}")

    model.to(device)
    model.eval()

    meta = ckpt.get("meta", {})
    dataset_meta = meta.get("dataset_meta", {}) if isinstance(meta, dict) else {}
    conv_seg_bias = state_dict["decode_head.conv_seg.bias"].detach().cpu().numpy().tolist()
    info = {
        "checkpoint_path": str(path),
        "checkpoint_size_bytes": int(path.stat().st_size),
        "checkpoint_sha256": actual_sha,
        "iter": int(meta.get("iter", -1)) if isinstance(meta, dict) else -1,
        "experiment_name": str(meta.get("experiment_name", "")) if isinstance(meta, dict) else "",
        "dataset_classes": list(dataset_meta.get("classes", [])) if isinstance(dataset_meta, dict) else [],
        "num_logit_channels": num_classes,
        "state_dict_tensor_count": len(state_dict),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "conv_seg_bias": [round(float(x), 6) for x in conv_seg_bias],
    }
    return model, info


# ---------------------------------------------------------------------------
# 3. Official Preprocessing, Aspect-Preserving Resize & Native Alignment
# ---------------------------------------------------------------------------


def compute_keep_ratio_size(
    native_hw: tuple[int, int],
    scale_wh: tuple[int, int] = DEFAULT_RESIZE_SCALE_WH,
) -> tuple[int, int]:
    """Exact match to `mmcv.rescale_size((w, h), scale_wh)` returning `(new_h, new_w)`."""
    h, w = int(native_hw[0]), int(native_hw[1])
    max_long = max(int(scale_wh[0]), int(scale_wh[1]))
    max_short = min(int(scale_wh[0]), int(scale_wh[1]))
    scale_factor = min(max_long / max(h, w), max_short / min(h, w))
    new_h = int(h * scale_factor + 0.5)
    new_w = int(w * scale_factor + 0.5)
    return new_h, new_w


def preprocess_solo_rgb(
    rgb_uint8: np.ndarray,
    scale_wh: tuple[int, int] = DEFAULT_RESIZE_SCALE_WH,
    mean_rgb: tuple[float, float, float] = DEFAULT_MEAN_RGB,
    std_rgb: tuple[float, float, float] = DEFAULT_STD_RGB,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Resize RGB uint8 keeping aspect ratio and normalize with SOLO SegDataPreProcessor stats."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3 or rgb_uint8.dtype != np.uint8:
        raise ValueError(f"Expected HxWx3 uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}")
    h, w = rgb_uint8.shape[:2]
    new_h, new_w = compute_keep_ratio_size((h, w), scale_wh=scale_wh)
    resized = np.asarray(
        Image.fromarray(rgb_uint8, mode="RGB").resize((new_w, new_h), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    mean = np.asarray(mean_rgb, dtype=np.float32)[None, None, :]
    std = np.asarray(std_rgb, dtype=np.float32)[None, None, :]
    norm = (resized - mean) / std
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    aspect_native = w / float(h)
    aspect_resized = new_w / float(new_h)
    meta = {
        "native_hw": [h, w],
        "resized_hw": [new_h, new_w],
        "scale_factor_w": new_w / float(w),
        "scale_factor_h": new_h / float(h),
        "aspect_native": aspect_native,
        "aspect_resized": aspect_resized,
        "aspect_rel_error": abs(aspect_resized - aspect_native) / aspect_native,
    }
    return tensor, meta


@torch.no_grad()
def run_solo_inference(
    model: SoloSegFormerSegmentor,
    rgb_uint8: np.ndarray,
    device: str | torch.device = "cpu",
    scale_wh: tuple[int, int] = DEFAULT_RESIZE_SCALE_WH,
    crop_size_hw: tuple[int, int] = DEFAULT_CROP_SIZE_HW,
    stride_hw: tuple[int, int] = DEFAULT_STRIDE_HW,
) -> dict[str, Any]:
    """Run deterministic SOLO slide inference and restore predictions to exact native `(H, W)`."""
    h, w = rgb_uint8.shape[:2]
    tensor, prep_meta = preprocess_solo_rgb(rgb_uint8, scale_wh=scale_wh)
    tensor = tensor.to(device)
    logits_resized = model.slide_inference(tensor, crop_size_hw=crop_size_hw, stride_hw=stride_hw)
    # Match BaseSegmentor.postprocess_result: resize logits back to native ori_shape via bilinear align_corners=False
    logits_native = F.interpolate(
        logits_resized,
        size=(h, w),
        mode="bilinear",
        align_corners=model.align_corners,
    ).squeeze(0)  # (C, H, W)
    probs_native = torch.softmax(logits_native, dim=0)
    pred_id = torch.argmax(logits_native, dim=0)  # (H, W)
    conf_pred = torch.gather(probs_native, 0, pred_id.unsqueeze(0)).squeeze(0)  # (H, W)

    logits_np = logits_native.detach().cpu().numpy().astype(np.float16)
    pred_np = pred_id.detach().cpu().numpy().astype(np.uint8)
    conf_np = conf_pred.detach().cpu().numpy().astype(np.float32)
    fg_prob_np = (1.0 - probs_native[0]).detach().cpu().numpy().astype(np.float32)

    unused_channel_pixels = int(np.count_nonzero(pred_np >= len(SOLO_CLASSES)))
    max_unused_prob = (
        float(probs_native[len(SOLO_CLASSES):].max().item())
        if logits_native.shape[0] > len(SOLO_CLASSES)
        else 0.0
    )

    if pred_np.shape != (h, w) or conf_np.shape != (h, w):
        raise RuntimeError(f"Native alignment mismatch: expected {(h, w)}, got {pred_np.shape}")

    return {
        "logits_f16": logits_np,
        "pred_id": pred_np,
        "new_id": map_pred_id_to_new_id(pred_np),
        "pred_conf": conf_np,
        "fg_prob": fg_prob_np,
        "preprocess": prep_meta,
        "unused_channel_pixels": unused_channel_pixels,
        "max_unused_channel_prob": max_unused_prob,
    }


# ---------------------------------------------------------------------------
# 4. Semantic -> Instance Extraction & Cache Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoloInstance:
    instance_id: int
    pred_id: int
    new_id: int
    class_name: str
    mask: np.ndarray  # bool (H, W)
    area_px: int
    bbox_xyxy: tuple[int, int, int, int]  # (x0, y0, x1_excl, y1_excl)


def extract_solo_instances(pred_id: np.ndarray) -> tuple[list[SoloInstance], np.ndarray, dict[str, Any]]:
    """Extract deterministic 4-connected instances per foreground class, plus audit against raw SOLO `label(semantics)`."""
    from scipy.ndimage import label as cc_label
    if pred_id.ndim != 2:
        raise ValueError(f"Expected 2D pred_id map, got {pred_id.shape}")
    h, w = pred_id.shape

    # Audit against literal `tools/semantic2instance.py` (`scipy.ndimage.label(semantics)`)
    raw_labeled, raw_count = cc_label(pred_id != 0)
    raw_multiclass_merges = 0
    if raw_count > 0:
        for cid in range(1, int(raw_count) + 1):
            classes_in_comp = np.unique(pred_id[raw_labeled == cid])
            if len(classes_in_comp) > 1:
                raw_multiclass_merges += 1

    candidates: list[tuple[int, int, int, int, int, int, np.ndarray]] = []
    for cls_id in SOLO_LIGHT_PRED_IDS:
        cls_mask = pred_id == cls_id
        if not cls_mask.any():
            continue
        comp_map, n_comp = cc_label(cls_mask)  # default 4-connectivity matching scipy.ndimage.label in SOLO
        for comp_idx in range(1, int(n_comp) + 1):
            m = comp_map == comp_idx
            ys, xs = np.nonzero(m)
            area = int(ys.size)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            candidates.append((cls_id, -area, y0, x0, y1, x1, m))

    # Deterministic ordering: class -> descending area -> top-left bbox
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    instances: list[SoloInstance] = []
    instance_map = np.zeros((h, w), dtype=np.int32)
    for idx, (cls_id, neg_area, y0, x0, y1, x1, m) in enumerate(candidates, start=1):
        instance_map[m] = idx
        instances.append(
            SoloInstance(
                instance_id=idx,
                pred_id=cls_id,
                new_id=SOLO_PRED_TO_NEW[cls_id],
                class_name=SOLO_PRED_TO_NAME[cls_id],
                mask=m,
                area_px=-neg_area,
                bbox_xyxy=(x0, y0, x1, y1),
            )
        )

    audit = {
        "connectivity": 4,
        "per_class_instance_count": len(instances),
        "raw_solo_script_component_count": int(raw_count),
        "raw_solo_multiclass_merges": int(raw_multiclass_merges),
    }
    return instances, instance_map, audit


def solo_cache_key(
    source_pixel_hash: str,
    checkpoint_sha256: str,
    cfg: dict[str, Any],
) -> str:
    payload = {
        "algorithm_version": R10_0_ALGORITHM_VERSION,
        "source_pixel_hash": source_pixel_hash,
        "checkpoint_sha256": checkpoint_sha256,
        "preprocessing": cfg["solo_reference"]["preprocessing"],
        "model": cfg["solo_reference"]["model"],
    }
    return digest(canonical_bytes(payload))


def save_solo_cache(
    cache_path: Path,
    cache_key: str,
    result: dict[str, Any],
    instance_map: np.ndarray,
    instance_audit: dict[str, Any],
    extra_meta: dict[str, Any],
) -> str:
    metadata = {
        "cache_key": cache_key,
        "algorithm_version": R10_0_ALGORITHM_VERSION,
        "preprocess": result["preprocess"],
        "unused_channel_pixels": result["unused_channel_pixels"],
        "max_unused_channel_prob": result["max_unused_channel_prob"],
        "instance_audit": instance_audit,
        **extra_meta,
    }
    buf = BytesIO()
    np.savez_compressed(
        buf,
        metadata=np.frombuffer(canonical_bytes(metadata), dtype=np.uint8),
        logits_f16=result["logits_f16"],
        pred_id=result["pred_id"],
        new_id=result["new_id"],
        pred_conf=result["pred_conf"],
        fg_prob=result["fg_prob"],
        instance_map=instance_map.astype(np.int32),
    )
    content = buf.getvalue()
    checksum = digest(content)
    atomic_write(cache_path, [checksum.encode("ascii") + b"\n", content])
    return checksum


def load_solo_cache(cache_path: Path, expected_cache_key: str) -> tuple[dict[str, Any], dict[str, np.ndarray], str] | None:
    if not cache_path.is_file():
        return None
    raw = cache_path.read_bytes()
    expected_sha, sep, body = raw.partition(b"\n")
    if not sep:
        return None
    actual_sha = digest(body)
    if actual_sha.encode("ascii") != expected_sha:
        return None
    with np.load(BytesIO(body), allow_pickle=False) as bundle:
        metadata = json.loads(bundle["metadata"].tobytes().decode("utf-8"))
        if metadata.get("cache_key") != expected_cache_key:
            return None
        arrays = {k: bundle[k] for k in bundle.files if k != "metadata"}
    return metadata, arrays, actual_sha


# ---------------------------------------------------------------------------
# 5. Geographic Permission Intersection, Feasibility (A-E) & Condition D Physics
# ---------------------------------------------------------------------------


def _quantiles_summary(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p25": 0.0, "p75": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
    q10, q25, q50, q75, q90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "mean": float(values.mean()),
        "median": float(q50),
        "p10": float(q10),
        "p25": float(q25),
        "p75": float(q75),
        "p90": float(q90),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _linear_luminance(rgb_uint8: np.ndarray) -> np.ndarray:
    lin = linear(rgb_uint8.astype(np.float32) / np.float32(255.0))
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def condition_d_light_only_physics(
    exposure_gain: float = 0.18,
    light_ratio_bounds: tuple[float, float] = (0.80, 1.20),
    glow_target_linear_y: float = 0.35,
) -> dict[str, Any]:
    """Exact analytical limits of Condition D (gain=0.18) under current R4.2 Light-only clamp [0.80, 1.20]."""
    r_min, r_max = float(light_ratio_bounds[0]), float(light_ratio_bounds[1])
    max_effective_linear_scale = exposure_gain * r_max

    def lin_to_srgb_255(y: float) -> float:
        y = max(0.0, min(1.0, y))
        s = 12.92 * y if y <= 0.0031308 else 1.055 * (y ** (1.0 / 2.4)) - 0.055
        return 255.0 * s

    reference_levels = []
    for label, x_lin in [
        ("dark_window_daytime", 0.05),
        ("mid_window_daytime", 0.15),
        ("bright_window_daytime", 0.40),
        ("pure_white_surface", 1.00),
    ]:
        t_lin = exposure_gain * x_lin
        max_l_lin = min(1.0, r_max * t_lin)
        min_l_lin = min(1.0, r_min * t_lin)
        required_ratio_for_glow = glow_target_linear_y / max(t_lin, 1e-8)
        reference_levels.append({
            "case": label,
            "x_linear": x_lin,
            "x_srgb_255": round(lin_to_srgb_255(x_lin), 2),
            "t_linear": round(t_lin, 6),
            "t_srgb_255": round(lin_to_srgb_255(t_lin), 2),
            "r42_light_min_linear": round(min_l_lin, 6),
            "r42_light_max_linear": round(max_l_lin, 6),
            "r42_light_max_srgb_255": round(lin_to_srgb_255(max_l_lin), 2),
            "max_srgb_gain_over_t": round(lin_to_srgb_255(max_l_lin) - lin_to_srgb_255(t_lin), 2),
            "required_ratio_over_t_for_glow_target": round(required_ratio_for_glow, 2),
            "reachable_under_r42_clamp": bool(max_l_lin >= glow_target_linear_y),
        })

    return {
        "exposure_gain": exposure_gain,
        "light_ratio_bounds": [r_min, r_max],
        "max_effective_linear_scale_vs_original": round(max_effective_linear_scale, 6),
        "max_possible_linear_output_on_white": round(max_effective_linear_scale, 6),
        "max_possible_srgb_255_on_white": round(lin_to_srgb_255(max_effective_linear_scale), 2),
        "glow_target_linear_y_diagnostic": glow_target_linear_y,
        "glow_target_srgb_255_diagnostic": round(lin_to_srgb_255(glow_target_linear_y), 2),
        "reference_levels": reference_levels,
    }


def analyze_slot_light_feasibility(
    *,
    sample_id: str,
    slot_id: str,
    source_id: str,
    country: str,
    group: str,
    rgb_x: np.ndarray,
    rgb_t: np.ndarray,
    rgb_r42: np.ndarray | None,
    pred_id: np.ndarray,
    pred_conf: np.ndarray,
    caps: np.ndarray,
    ui_mask: np.ndarray,
    protected_t1_dilated: np.ndarray,
    stage1_regions: list[dict[str, Any]],
    stage1_masks: np.ndarray,
    stage2_rows: list[dict[str, Any]],
    stage2_masks: np.ndarray,
    depth_norm: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute complete per-instance and per-slot SOLO light feasibility audit for one D slot."""
    from scipy.ndimage import distance_transform_edt, label as cc_label
    h, w = pred_id.shape
    for name, arr in [
        ("caps", caps),
        ("ui_mask", ui_mask),
        ("protected_t1_dilated", protected_t1_dilated),
        ("pred_conf", pred_conf),
        ("depth_norm", depth_norm),
    ]:
        if arr.shape != (h, w):
            raise ValueError(f"Shape mismatch for {name}: {arr.shape} vs {(h, w)}")

    mask_k = caps == KEEP
    mask_l = caps == LIGHT
    mask_r = caps == INPAINT
    mask_ui = ui_mask.astype(bool)

    # Hard GeoCERA invariants: K/L/R partition the entire image, and UI is strictly a subset of K
    if not np.array_equal((mask_k.astype(np.uint8) + mask_l.astype(np.uint8) + mask_r.astype(np.uint8)), np.ones((h, w), dtype=np.uint8)):
        raise ValueError(f"K/L/R masks do not form an exact partition on {sample_id}")
    if np.any(mask_ui & ~mask_k):
        raise ValueError(f"UI mask contains non-Keep pixels on {sample_id}")

    mask_edit_global = (mask_l | mask_r) & ~mask_ui
    dist_to_k = distance_transform_edt(~mask_k).astype(np.float32)

    # Precompute Stage 1 semantic group union masks (excluding 'scene' tier)
    groups_cfg = cfg["analysis"]["geocera_semantic_groups"]
    class_policy_map = {c["pred_id"]: c for c in cfg["solo_reference"]["classes"]}
    thresholds = [float(t) for t in cfg["analysis"]["coverage_thresholds_diagnostic"]]
    r42_d = cfg["analysis"]["r42_condition_d"]
    r_max = float(r42_d["light_ratio_bounds"][1])
    glow_target_y = float(r42_d["glow_target_linear_y_diagnostic"])

    t1_raw_mask = np.zeros((h, w), dtype=bool)
    any_seg_mask = np.zeros((h, w), dtype=bool)
    group_masks: dict[str, np.ndarray] = {g: np.zeros((h, w), dtype=bool) for g in groups_cfg}
    label_to_mask: dict[str, np.ndarray] = {}
    label_to_tier: dict[str, str] = {}

    for reg, m in zip(stage1_regions, stage1_masks, strict=True):
        tier = str(reg.get("tier", ""))
        if tier == "scene":
            continue
        lbl = str(reg.get("semantic_label", ""))
        m_bool = m.astype(bool)
        if not m_bool.any():
            continue
        any_seg_mask |= m_bool
        if tier == "T1":
            t1_raw_mask |= m_bool
        if lbl not in label_to_mask:
            label_to_mask[lbl] = m_bool.copy()
            label_to_tier[lbl] = tier
        else:
            label_to_mask[lbl] |= m_bool
        for gname, glabels in groups_cfg.items():
            if lbl in glabels:
                group_masks[gname] |= m_bool

    unsegmented_mask = (~any_seg_mask) & (~mask_ui)

    # Build per-pixel XAI u map from Stage 2 B3 regions (mean across overlapping regions if any)
    xai_u_sum = np.zeros((h, w), dtype=np.float64)
    xai_u_cnt = np.zeros((h, w), dtype=np.int32)
    xai_any_region = np.zeros((h, w), dtype=bool)
    for row, m in zip(stage2_rows, stage2_masks, strict=True):
        m_bool = m.astype(bool)
        if not m_bool.any():
            continue
        xai_any_region |= m_bool
        u_val = row.get("B3", {}).get("u")
        if u_val is not None and math.isfinite(float(u_val)):
            xai_u_sum[m_bool] += float(u_val)
            xai_u_cnt[m_bool] += 1
    xai_u_valid = xai_u_cnt > 0
    xai_u_map = np.full((h, w), np.nan, dtype=np.float32)
    xai_u_map[xai_u_valid] = (xai_u_sum[xai_u_valid] / xai_u_cnt[xai_u_valid]).astype(np.float32)

    # Luminance maps for Condition D physics verification
    lum_x = _linear_luminance(rgb_x)
    lum_t = _linear_luminance(rgb_t)
    lum_r42 = _linear_luminance(rgb_r42) if rgb_r42 is not None else None

    instances, instance_map, inst_audit = extract_solo_instances(pred_id)

    instance_rows: list[dict[str, Any]] = []
    protected_union = np.zeros((h, w), dtype=bool)
    editable_union = np.zeros((h, w), dtype=bool)
    compatible_union = np.zeros((h, w), dtype=bool)

    for inst in instances:
        m = inst.mask
        area = inst.area_px
        k_px = int(np.count_nonzero(m & mask_k))
        l_px = int(np.count_nonzero(m & mask_l))
        r_px = int(np.count_nonzero(m & mask_r))
        ui_px = int(np.count_nonzero(m & mask_ui))
        m_edit = m & mask_edit_global
        edit_px = int(np.count_nonzero(m_edit))
        if edit_px != l_px + r_px:
            raise AssertionError(f"Edit pixel invariant violated on {sample_id} inst {inst.instance_id}")

        f_k = k_px / float(area)
        f_l = l_px / float(area)
        f_r = r_px / float(area)
        f_ui = ui_px / float(area)
        cov_edit = edit_px / float(area)
        if abs((f_k + f_l + f_r) - 1.0) > 1e-12:
            raise AssertionError(f"f_K + f_L + f_R != 1 on {sample_id} inst {inst.instance_id}")

        protected_union |= (m & mask_k)
        editable_union |= m_edit

        if edit_px == 0:
            edit_category = "fully_protected"
        elif edit_px == area:
            edit_category = "fully_editable"
        else:
            edit_category = "partially_editable"

        # Fragmentation of remaining editable mask M_i_edit
        if edit_px > 0:
            edit_cc, edit_n_comp = cc_label(m_edit)
            comp_sizes = np.bincount(edit_cc.ravel())[1:]
            largest_comp_px = int(comp_sizes.max()) if comp_sizes.size else 0
            largest_comp_frac = largest_comp_px / float(edit_px)
            dk_edit = dist_to_k[m_edit]
            dist_k_edit_mean = float(dk_edit.mean())
            dist_k_edit_median = float(np.median(dk_edit))
            dist_k_edit_max = float(dk_edit.max())
        else:
            edit_n_comp = 0
            largest_comp_px = 0
            largest_comp_frac = 0.0
            dist_k_edit_mean = 0.0
            dist_k_edit_median = 0.0
            dist_k_edit_max = 0.0
        dist_k_all_mean = float(dist_to_k[m].mean())

        # Confidence stats
        conf_stats = _quantiles_summary(pred_conf[m])

        # Stage 1 semantic parent overlaps
        parent_overlaps: list[tuple[int, str, str]] = []
        for lbl, lmask in label_to_mask.items():
            ov = int(np.count_nonzero(m & lmask))
            if ov > 0:
                parent_overlaps.append((ov, lbl, label_to_tier[lbl]))
        unseg_ov = int(np.count_nonzero(m & unsegmented_mask))
        if unseg_ov > 0:
            parent_overlaps.append((unseg_ov, "unsegmented_unknown", "unknown"))
        if ui_px > 0:
            parent_overlaps.append((ui_px, "ui_overlay", "UI"))
        parent_overlaps.sort(key=lambda t: (-t[0], t[1]))
        if parent_overlaps:
            primary_parent_px, primary_parent_lbl, primary_parent_tier = parent_overlaps[0]
            primary_parent_frac = primary_parent_px / float(area)
        else:
            primary_parent_lbl, primary_parent_tier, primary_parent_frac = "none", "none", 0.0

        # Group overlap fractions
        ov_t1_raw = int(np.count_nonzero(m & t1_raw_mask)) / float(area)
        ov_t1_dil = int(np.count_nonzero(m & protected_t1_dilated)) / float(area)
        ov_unseg = unseg_ov / float(area)
        ov_groups = {
            gname: int(np.count_nonzero(m & gmask)) / float(area)
            for gname, gmask in group_masks.items()
        }

        # XAI evidence u stats on this instance
        inst_xai_valid = m & xai_u_valid
        xai_valid_px = int(np.count_nonzero(inst_xai_valid))
        xai_any_px = int(np.count_nonzero(m & xai_any_region))
        if xai_valid_px > 0:
            u_vals = xai_u_map[inst_xai_valid]
            xai_u_mean = float(u_vals.mean())
            xai_u_median = float(np.median(u_vals))
            xai_u_max = float(u_vals.max())
        else:
            xai_u_mean = float("nan")
            xai_u_median = float("nan")
            xai_u_max = float("nan")

        # Feasibility levels A -> E
        cls_cfg = class_policy_map[inst.pred_id]
        compat_parents = list(cls_cfg.get("compatible_geocera_parents", []))
        compat_parent_mask = np.zeros((h, w), dtype=bool)
        for p_lbl in compat_parents:
            if p_lbl in label_to_mask:
                compat_parent_mask |= label_to_mask[p_lbl]
        m_compat = m_edit & mask_l & compat_parent_mask
        compat_px = int(np.count_nonzero(m_compat))
        compat_cov = compat_px / float(area)
        compatible_union |= m_compat

        level_a_detected = True
        level_b_spatially_editable = edit_px > 0
        level_c_semantically_compatible = (len(compat_parents) > 0) and (compat_px > 0)

        # Level D (R4.2-compatible illumination): can current R4.2 Light-only (h in [0.8, 1.2], S_L=0)
        # brighten the compatible window pixels to diagnostic glowing luminance target?
        eval_mask = m_compat if compat_px > 0 else (m_edit if edit_px > 0 else m)
        x_y_mean = float(lum_x[eval_mask].mean())
        t_y_mean = float(lum_t[eval_mask].mean())
        r42_max_theoretical_y = min(1.0, r_max * t_y_mean)
        r42_y_mean = float(lum_r42[eval_mask].mean()) if lum_r42 is not None else float("nan")
        r42_over_t_ratio = (
            float((lum_r42[eval_mask].mean() + 1e-6) / (lum_t[eval_mask].mean() + 1e-6))
            if lum_r42 is not None
            else float("nan")
        )
        level_d_r42_compatible = bool(level_c_semantically_compatible and (r42_max_theoretical_y >= glow_target_y))

        # Level E (Potential experimental illumination preserving Hard Keep):
        # semantically compatible window pixels in L that require an expanded Light-only mechanism beyond [0.8, 1.2].
        level_e_potential_experimental = bool(level_c_semantically_compatible)

        # Track street_light protrusion into R or L separately (transparent diagnostic)
        streetlight_protrusion_edit = bool(inst.class_name == "street_light" and edit_px > 0)

        # Depth stats
        d_vals = depth_norm[m]
        depth_mean = float(d_vals.mean())
        depth_median = float(np.median(d_vals))

        row_dict: dict[str, Any] = {
            "sample_id": sample_id,
            "slot_id": slot_id,
            "source_id": source_id,
            "country": country,
            "group": group,
            "instance_id": inst.instance_id,
            "pred_id": inst.pred_id,
            "new_id": inst.new_id,
            "class_name": inst.class_name,
            "area_px": area,
            "bbox_x0": inst.bbox_xyxy[0],
            "bbox_y0": inst.bbox_xyxy[1],
            "bbox_x1": inst.bbox_xyxy[2],
            "bbox_y1": inst.bbox_xyxy[3],
            "k_px": k_px,
            "l_px": l_px,
            "r_px": r_px,
            "ui_px": ui_px,
            "edit_px": edit_px,
            "compat_px": compat_px,
            "f_K": f_k,
            "f_L": f_l,
            "f_R": f_r,
            "f_UI": f_ui,
            "f_sum_check": f_k + f_l + f_r,
            "coverage_edit": cov_edit,
            "coverage_compat": compat_cov,
            "edit_category": edit_category,
            "edit_n_components": int(edit_n_comp),
            "edit_largest_component_px": largest_comp_px,
            "edit_largest_component_frac": largest_comp_frac,
            "is_fragmented": bool(edit_n_comp > 1),
            "dist_to_K_all_mean": dist_k_all_mean,
            "dist_to_K_edit_mean": dist_k_edit_mean,
            "dist_to_K_edit_median": dist_k_edit_median,
            "dist_to_K_edit_max": dist_k_edit_max,
            "conf_mean": conf_stats["mean"],
            "conf_median": conf_stats["median"],
            "conf_p10": conf_stats["p10"],
            "conf_p25": conf_stats["p25"],
            "conf_p75": conf_stats["p75"],
            "conf_p90": conf_stats["p90"],
            "conf_min": conf_stats["min"],
            "conf_max": conf_stats["max"],
            "primary_semantic_parent": primary_parent_lbl,
            "primary_semantic_tier": primary_parent_tier,
            "primary_semantic_overlap_frac": primary_parent_frac,
            "overlap_t1_raw_frac": ov_t1_raw,
            "overlap_t1_dilated_frac": ov_t1_dil,
            "overlap_building_frac": ov_groups["building_like"],
            "overlap_vehicle_frac": ov_groups["vehicle"],
            "overlap_sign_text_frac": ov_groups["sign_text"],
            "overlap_traffic_light_t1_frac": ov_groups["traffic_light"],
            "overlap_pole_bollard_frac": ov_groups["pole_bollard"],
            "overlap_road_sidewalk_frac": ov_groups["road_sidewalk"],
            "overlap_sky_cloud_frac": ov_groups["sky_cloud"],
            "overlap_vegetation_frac": ov_groups["vegetation"],
            "overlap_unsegmented_frac": ov_unseg,
            "xai_any_region_frac": xai_any_px / float(area),
            "xai_valid_u_frac": xai_valid_px / float(area),
            "xai_u_mean": xai_u_mean,
            "xai_u_median": xai_u_median,
            "xai_u_max": xai_u_max,
            "depth_norm_mean": depth_mean,
            "depth_norm_median": depth_median,
            "lum_x_mean": x_y_mean,
            "lum_t_mean": t_y_mean,
            "lum_r42_max_theoretical": r42_max_theoretical_y,
            "lum_r42_actual_mean": r42_y_mean,
            "lum_r42_over_t_ratio": r42_over_t_ratio,
            "level_A_detected": level_a_detected,
            "level_B_spatially_editable": level_b_spatially_editable,
            "level_C_semantically_compatible": level_c_semantically_compatible,
            "level_D_r42_compatible": level_d_r42_compatible,
            "level_E_potential_experimental": level_e_potential_experimental,
            "streetlight_protrusion_edit": streetlight_protrusion_edit,
            "semantic_compat_policy": cls_cfg["semantic_compat_policy"],
        }
        for th in thresholds:
            key = f"cov_ge_{int(round(th * 100)):02d}"
            row_dict[key] = bool(cov_edit >= th)
            row_dict[f"compat_cov_ge_{int(round(th * 100)):02d}"] = bool(level_c_semantically_compatible and compat_cov >= th)
        instance_rows.append(row_dict)

    # Slot-level aggregate summary
    fg_mask = pred_id > 0
    total_px = int(h * w)
    fg_px = int(np.count_nonzero(fg_mask))
    fg_k_px = int(np.count_nonzero(fg_mask & mask_k))
    fg_l_px = int(np.count_nonzero(fg_mask & mask_l))
    fg_r_px = int(np.count_nonzero(fg_mask & mask_r))
    fg_ui_px = int(np.count_nonzero(fg_mask & mask_ui))
    fg_edit_px = int(np.count_nonzero(fg_mask & mask_edit_global))
    fg_compat_px = int(np.count_nonzero(compatible_union))

    cat_counts = Counter(r["edit_category"] for r in instance_rows)
    class_counts = Counter(r["class_name"] for r in instance_rows)
    n_inst = len(instance_rows)

    slot_summary: dict[str, Any] = {
        "sample_id": sample_id,
        "slot_id": slot_id,
        "source_id": source_id,
        "country": country,
        "group": group,
        "height": h,
        "width": w,
        "total_image_px": total_px,
        "image_K_frac": float(mask_k.mean()),
        "image_L_frac": float(mask_l.mean()),
        "image_R_frac": float(mask_r.mean()),
        "image_UI_frac": float(mask_ui.mean()),
        "n_instances_A_detected": n_inst,
        "n_instances_B_spatially_editable": sum(1 for r in instance_rows if r["level_B_spatially_editable"]),
        "n_instances_C_semantically_compatible": sum(1 for r in instance_rows if r["level_C_semantically_compatible"]),
        "n_instances_D_r42_compatible": sum(1 for r in instance_rows if r["level_D_r42_compatible"]),
        "n_instances_E_potential_experimental": sum(1 for r in instance_rows if r["level_E_potential_experimental"]),
        "n_instances_fully_protected": int(cat_counts.get("fully_protected", 0)),
        "n_instances_partially_editable": int(cat_counts.get("partially_editable", 0)),
        "n_instances_fully_editable": int(cat_counts.get("fully_editable", 0)),
        "n_instances_fragmented": sum(1 for r in instance_rows if r["is_fragmented"]),
        "n_instances_raw_solo_script": inst_audit["raw_solo_script_component_count"],
        "n_raw_solo_multiclass_merges": inst_audit["raw_solo_multiclass_merges"],
        "light_total_px": fg_px,
        "light_image_frac": fg_px / float(total_px),
        "light_K_px": fg_k_px,
        "light_L_px": fg_l_px,
        "light_R_px": fg_r_px,
        "light_UI_px": fg_ui_px,
        "light_edit_px": fg_edit_px,
        "light_compat_px": fg_compat_px,
        "light_f_K": (fg_k_px / float(fg_px)) if fg_px > 0 else 0.0,
        "light_f_L": (fg_l_px / float(fg_px)) if fg_px > 0 else 0.0,
        "light_f_R": (fg_r_px / float(fg_px)) if fg_px > 0 else 0.0,
        "light_f_UI": (fg_ui_px / float(fg_px)) if fg_px > 0 else 0.0,
        "light_coverage_edit": (fg_edit_px / float(fg_px)) if fg_px > 0 else 0.0,
        "light_coverage_compat": (fg_compat_px / float(fg_px)) if fg_px > 0 else 0.0,
        "mean_conf_fg": float(pred_conf[fg_mask].mean()) if fg_px > 0 else 0.0,
        "median_conf_fg": float(np.median(pred_conf[fg_mask])) if fg_px > 0 else 0.0,
    }
    for cls in SOLO_CLASSES:
        if cls["is_light_source"]:
            cname = cls["name"]
            slot_summary[f"count_{cname}"] = int(class_counts.get(cname, 0))
            slot_summary[f"px_{cname}"] = int(np.count_nonzero(pred_id == cls["pred_id"]))

    return {
        "slot_summary": slot_summary,
        "instances": instance_rows,
        "instance_map": instance_map,
        "instance_audit": inst_audit,
        "protected_union": protected_union,
        "editable_union": editable_union,
        "compatible_union": compatible_union,
    }


def aggregate_feasibility_tables(
    slot_summaries: list[dict[str, Any]],
    all_instances: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Build per-class, permission-summary (levels A-E), and coverage-sensitivity tables."""
    thresholds = [float(t) for t in cfg["analysis"]["coverage_thresholds_diagnostic"]]
    area_bins = [int(a) for a in cfg["analysis"]["experimental_area_bins_px_diagnostic"]]

    # 1. Per-class summary (covering ALL 9 foreground classes even if 0 detections!)
    per_class_rows: list[dict[str, Any]] = []
    total_inst = len(all_instances)
    total_px = sum(r["area_px"] for r in all_instances)

    for cls in SOLO_CLASSES:
        if not cls["is_light_source"]:
            continue
        cname = cls["name"]
        rows = [r for r in all_instances if r["pred_id"] == cls["pred_id"]]
        n = len(rows)
        px = sum(r["area_px"] for r in rows)
        k_px = sum(r["k_px"] for r in rows)
        l_px = sum(r["l_px"] for r in rows)
        r_px = sum(r["r_px"] for r in rows)
        ui_px = sum(r["ui_px"] for r in rows)
        edit_px = sum(r["edit_px"] for r in rows)
        compat_px = sum(r["compat_px"] for r in rows)
        slots_present = len({r["sample_id"] for r in rows})
        slots_editable = len({r["sample_id"] for r in rows if r["level_B_spatially_editable"]})
        slots_compat = len({r["sample_id"] for r in rows if r["level_C_semantically_compatible"]})
        confs = [r["conf_mean"] for r in rows]
        u_vals = [r["xai_u_mean"] for r in rows if math.isfinite(r["xai_u_mean"])]
        per_class_rows.append({
            "pred_id": cls["pred_id"],
            "new_id": cls["new_id"],
            "class_name": cname,
            "slots_present": slots_present,
            "slots_with_editable": slots_editable,
            "slots_with_compatible": slots_compat,
            "n_instances_A": n,
            "share_of_instances": (n / float(total_inst)) if total_inst > 0 else 0.0,
            "n_instances_B_editable": sum(1 for r in rows if r["level_B_spatially_editable"]),
            "n_instances_C_compatible": sum(1 for r in rows if r["level_C_semantically_compatible"]),
            "n_instances_D_r42_compatible": sum(1 for r in rows if r["level_D_r42_compatible"]),
            "n_instances_E_experimental": sum(1 for r in rows if r["level_E_potential_experimental"]),
            "n_fully_protected": sum(1 for r in rows if r["edit_category"] == "fully_protected"),
            "n_partially_editable": sum(1 for r in rows if r["edit_category"] == "partially_editable"),
            "n_fully_editable": sum(1 for r in rows if r["edit_category"] == "fully_editable"),
            "n_fragmented": sum(1 for r in rows if r["is_fragmented"]),
            "total_px": px,
            "share_of_px": (px / float(total_px)) if total_px > 0 else 0.0,
            "k_px": k_px,
            "l_px": l_px,
            "r_px": r_px,
            "ui_px": ui_px,
            "edit_px": edit_px,
            "compat_px": compat_px,
            "pixel_f_K": (k_px / float(px)) if px > 0 else 0.0,
            "pixel_f_L": (l_px / float(px)) if px > 0 else 0.0,
            "pixel_f_R": (r_px / float(px)) if px > 0 else 0.0,
            "pixel_f_UI": (ui_px / float(px)) if px > 0 else 0.0,
            "pixel_coverage_edit": (edit_px / float(px)) if px > 0 else 0.0,
            "pixel_coverage_compat": (compat_px / float(px)) if px > 0 else 0.0,
            "mean_instance_coverage_edit": float(np.mean([r["coverage_edit"] for r in rows])) if n > 0 else 0.0,
            "median_instance_coverage_edit": float(np.median([r["coverage_edit"] for r in rows])) if n > 0 else 0.0,
            "mean_conf": float(np.mean(confs)) if confs else 0.0,
            "median_conf": float(np.median(confs)) if confs else 0.0,
            "n_with_valid_xai_u": len(u_vals),
            "mean_xai_u": float(np.mean(u_vals)) if u_vals else float("nan"),
            "median_xai_u": float(np.median(u_vals)) if u_vals else float("nan"),
        })

    # Add ALL row
    all_k_px = sum(r["k_px"] for r in all_instances)
    all_l_px = sum(r["l_px"] for r in all_instances)
    all_r_px = sum(r["r_px"] for r in all_instances)
    all_ui_px = sum(r["ui_px"] for r in all_instances)
    all_edit_px = sum(r["edit_px"] for r in all_instances)
    all_compat_px = sum(r["compat_px"] for r in all_instances)
    all_confs = [r["conf_mean"] for r in all_instances]
    all_u = [r["xai_u_mean"] for r in all_instances if math.isfinite(r["xai_u_mean"])]
    per_class_rows.append({
        "pred_id": -1,
        "new_id": -1,
        "class_name": "ALL_LIGHT_SOURCES",
        "slots_present": len({r["sample_id"] for r in all_instances}),
        "slots_with_editable": len({r["sample_id"] for r in all_instances if r["level_B_spatially_editable"]}),
        "slots_with_compatible": len({r["sample_id"] for r in all_instances if r["level_C_semantically_compatible"]}),
        "n_instances_A": total_inst,
        "share_of_instances": 1.0 if total_inst > 0 else 0.0,
        "n_instances_B_editable": sum(1 for r in all_instances if r["level_B_spatially_editable"]),
        "n_instances_C_compatible": sum(1 for r in all_instances if r["level_C_semantically_compatible"]),
        "n_instances_D_r42_compatible": sum(1 for r in all_instances if r["level_D_r42_compatible"]),
        "n_instances_E_experimental": sum(1 for r in all_instances if r["level_E_potential_experimental"]),
        "n_fully_protected": sum(1 for r in all_instances if r["edit_category"] == "fully_protected"),
        "n_partially_editable": sum(1 for r in all_instances if r["edit_category"] == "partially_editable"),
        "n_fully_editable": sum(1 for r in all_instances if r["edit_category"] == "fully_editable"),
        "n_fragmented": sum(1 for r in all_instances if r["is_fragmented"]),
        "total_px": total_px,
        "share_of_px": 1.0 if total_px > 0 else 0.0,
        "k_px": all_k_px,
        "l_px": all_l_px,
        "r_px": all_r_px,
        "ui_px": all_ui_px,
        "edit_px": all_edit_px,
        "compat_px": all_compat_px,
        "pixel_f_K": (all_k_px / float(total_px)) if total_px > 0 else 0.0,
        "pixel_f_L": (all_l_px / float(total_px)) if total_px > 0 else 0.0,
        "pixel_f_R": (all_r_px / float(total_px)) if total_px > 0 else 0.0,
        "pixel_f_UI": (all_ui_px / float(total_px)) if total_px > 0 else 0.0,
        "pixel_coverage_edit": (all_edit_px / float(total_px)) if total_px > 0 else 0.0,
        "pixel_coverage_compat": (all_compat_px / float(total_px)) if total_px > 0 else 0.0,
        "mean_instance_coverage_edit": float(np.mean([r["coverage_edit"] for r in all_instances])) if total_inst > 0 else 0.0,
        "median_instance_coverage_edit": float(np.median([r["coverage_edit"] for r in all_instances])) if total_inst > 0 else 0.0,
        "mean_conf": float(np.mean(all_confs)) if all_confs else 0.0,
        "median_conf": float(np.median(all_confs)) if all_confs else 0.0,
        "n_with_valid_xai_u": len(all_u),
        "mean_xai_u": float(np.mean(all_u)) if all_u else float("nan"),
        "median_xai_u": float(np.median(all_u)) if all_u else float("nan"),
    })

    # 2. Permission / feasibility summary (Levels A-E + diagnostic sub-bins)
    def _level_row(level_id: str, label: str, subset: list[dict[str, Any]], px_key: str) -> dict[str, Any]:
        n_sub = len(subset)
        px_sub = sum(r[px_key] for r in subset)
        slots_sub = sorted({r["sample_id"] for r in subset})
        return {
            "level": level_id,
            "description": label,
            "n_slots_with_ge1": len(slots_sub),
            "slots_with_ge1": ";".join(slots_sub),
            "n_instances": n_sub,
            "frac_of_A_instances": (n_sub / float(total_inst)) if total_inst > 0 else 0.0,
            "usable_px": px_sub,
            "frac_of_A_px": (px_sub / float(total_px)) if total_px > 0 else 0.0,
        }

    perm_rows = [
        _level_row("A", "Detected SOLO light sources (all foreground classes 1..9)", all_instances, "area_px"),
        _level_row("B", "Spatially editable sources (coverage_edit > 0, outside K/UI)", [r for r in all_instances if r["level_B_spatially_editable"]], "edit_px"),
        _level_row("C", "Semantically compatible sources (building windows inside building/house/storefront in L)", [r for r in all_instances if r["level_C_semantically_compatible"]], "compat_px"),
        _level_row("D", "R4.2-compatible illumination (Level C reachable to diagnostic glow target under h in [0.80, 1.20], gain=0.18)", [r for r in all_instances if r["level_D_r42_compatible"]], "compat_px"),
        _level_row("E", "Potential experimental illumination (Level C preserving Hard Keep via expanded Light-only)", [r for r in all_instances if r["level_E_potential_experimental"]], "compat_px"),
    ]
    for abin in area_bins:
        perm_rows.append(
            _level_row(
                f"E_area_ge_{abin}",
                f"Diagnostic subset of Level E with compatible editable area >= {abin} px",
                [r for r in all_instances if r["level_E_potential_experimental"] and r["compat_px"] >= abin],
                "compat_px",
            )
        )
    perm_rows.append(
        _level_row(
            "Diag_streetlight_protrusion",
            "Diagnostic: street_light instances with pixels protruding into L or R (not promoted to Level C)",
            [r for r in all_instances if r["streetlight_protrusion_edit"]],
            "edit_px",
        )
    )

    # 3. Coverage sensitivity table (diagnostic thresholds)
    sens_rows: list[dict[str, Any]] = []
    for scope_name, scope_rows in [
        ("ALL_LIGHT_SOURCES", all_instances),
        *[(c["name"], [r for r in all_instances if r["pred_id"] == c["pred_id"]]) for c in SOLO_CLASSES if c["is_light_source"]],
    ]:
        n_scope = len(scope_rows)
        px_scope = sum(r["area_px"] for r in scope_rows)
        for th in [0.0, *thresholds, 1.0]:
            if th == 0.0:
                matched_b = [r for r in scope_rows if r["coverage_edit"] > 0.0]
                matched_c = [r for r in scope_rows if r["level_C_semantically_compatible"] and r["coverage_compat"] > 0.0]
                th_label = ">0.00"
            elif th == 1.0:
                matched_b = [r for r in scope_rows if r["coverage_edit"] >= 1.0 - 1e-12]
                matched_c = [r for r in scope_rows if r["level_C_semantically_compatible"] and r["coverage_compat"] >= 1.0 - 1e-12]
                th_label = "==1.00"
            else:
                matched_b = [r for r in scope_rows if r["coverage_edit"] >= th]
                matched_c = [r for r in scope_rows if r["level_C_semantically_compatible"] and r["coverage_compat"] >= th]
                th_label = f">={th:.2f}"
            sens_rows.append({
                "scope": scope_name,
                "threshold": th_label,
                "n_scope_instances": n_scope,
                "n_spatial_B_surviving": len(matched_b),
                "frac_spatial_B_surviving": (len(matched_b) / float(n_scope)) if n_scope > 0 else 0.0,
                "px_spatial_B_edit": sum(r["edit_px"] for r in matched_b),
                "frac_px_spatial_B": (sum(r["edit_px"] for r in matched_b) / float(px_scope)) if px_scope > 0 else 0.0,
                "slots_spatial_B": len({r["sample_id"] for r in matched_b}),
                "n_compat_C_surviving": len(matched_c),
                "frac_compat_C_surviving": (len(matched_c) / float(n_scope)) if n_scope > 0 else 0.0,
                "px_compat_C": sum(r["compat_px"] for r in matched_c),
                "frac_px_compat_C": (sum(r["compat_px"] for r in matched_c) / float(px_scope)) if px_scope > 0 else 0.0,
                "slots_compat_C": len({r["sample_id"] for r in matched_c}),
            })

    return {
        "per_class": per_class_rows,
        "permission_summary": perm_rows,
        "coverage_sensitivity": sens_rows,
    }
