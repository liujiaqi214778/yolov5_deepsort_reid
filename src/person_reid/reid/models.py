"""Configurable registry of modern distilled lightweight Vision/ReID encoders (via `timm` & `OSNet`).

Each preset defines:
- HuggingFace / `timm` backbone identifier (or built-in `osnet_*`)
- Optimal input crop `(height, width)`
- Native output embedding dimension
- Recommended cosine distance threshold (`1 - cos_sim`) calibrated to its embedding geometry
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from person_reid.reid.osnet import OSNET_CONFIGS, build_osnet


@dataclass(frozen=True, slots=True)
class ReidModelSpec:
    """Metadata and construction parameters for a registered ReID feature model."""

    key: str
    family: str  # "timm" or "osnet"
    model_id: str
    input_size: tuple[int, int]  # (H, W)
    embed_dim: int
    default_max_cosine_dist: float
    timm_kwargs: dict[str, Any] = field(default_factory=dict)
    reparameterize: bool = False
    description: str = ""


REID_MODEL_REGISTRY: dict[str, ReidModelSpec] = {
    "dinov2_vits14": ReidModelSpec(
        key="dinov2_vits14",
        family="timm",
        model_id="vit_small_patch14_dinov2.lvd142m",
        input_size=(252, 126),  # 18x9 patches: preserves 2:1 person aspect ratio with 162 tokens
        embed_dim=384,
        default_max_cosine_dist=0.35,
        timm_kwargs={"num_classes": 0, "dynamic_img_size": True},
        description="DINOv2 ViT-S/14 (22.1M, distilled from 1.1B DINOv2-ViT-g/14, Meta 2023/2024)",
    ),
    "dinov3_vits16": ReidModelSpec(
        key="dinov3_vits16",
        family="timm",
        model_id="vit_small_patch16_dinov3.lvd1689m",
        input_size=(256, 128),  # 16x8 patches: 128 tokens
        embed_dim=384,
        default_max_cosine_dist=0.35,
        timm_kwargs={"num_classes": 0, "dynamic_img_size": True},
        description="DINOv3 ViT-S/16 (21.6M, distilled from 7B DINOv3-ViT-7B, Meta 2025)",
    ),
    "mobileclip2_s0": ReidModelSpec(
        key="mobileclip2_s0",
        family="timm",
        model_id="fastvit_mci0.apple_mclip2_dfndr2b",
        input_size=(256, 256),
        embed_dim=512,
        default_max_cosine_dist=0.26,
        timm_kwargs={},  # Keeps distilled 512-D CLIP projection head
        reparameterize=True,
        description="MobileCLIP2-S0 FastViT-MCi0 (11.4M, multi-teacher CLIP distilled, Apple 2025)",
    ),
    "tinyclip_8m": ReidModelSpec(
        key="tinyclip_8m",
        family="timm",
        model_id="vit_xsmall_patch16_clip_224.tinyclip_yfcc15m",
        input_size=(224, 224),
        embed_dim=512,
        default_max_cosine_dist=0.26,
        timm_kwargs={},  # Keeps distilled 512-D CLIP projection head
        description="TinyCLIP ViT-8M/16 (8.3M, affinity-mimicking CLIP distilled, ICCV 2023)",
    ),
    "tinyclip_39m": ReidModelSpec(
        key="tinyclip_39m",
        family="timm",
        model_id="vit_medium_patch16_clip_224.tinyclip_yfcc15m",
        input_size=(224, 224),
        embed_dim=512,
        default_max_cosine_dist=0.26,
        timm_kwargs={},
        description="TinyCLIP ViT-39M/16 (38.6M, affinity-mimicking CLIP distilled, ICCV 2023)",
    ),
    "eva02_tiny": ReidModelSpec(
        key="eva02_tiny",
        family="timm",
        model_id="eva02_tiny_patch14_224.mim_in22k",
        input_size=(224, 224),
        embed_dim=192,
        default_max_cosine_dist=0.30,
        timm_kwargs={"num_classes": 0},
        description="EVA-02-Tiny (5.5M, MIM distilled from 1B EVA-CLIP, BAAI 2023)",
    ),
    "tinyvit_5m": ReidModelSpec(
        key="tinyvit_5m",
        family="timm",
        model_id="tiny_vit_5m_224.dist_in22k",
        input_size=(224, 224),
        embed_dim=320,
        default_max_cosine_dist=0.30,
        timm_kwargs={"num_classes": 0},
        description="TinyViT-5M (5.1M, fast pretraining distilled on IN-22k, ECCV 2022)",
    ),
    "tinyvit_11m": ReidModelSpec(
        key="tinyvit_11m",
        family="timm",
        model_id="tiny_vit_11m_224.dist_in22k",
        input_size=(224, 224),
        embed_dim=448,
        default_max_cosine_dist=0.30,
        timm_kwargs={"num_classes": 0},
        description="TinyViT-11M (10.5M, fast pretraining distilled on IN-22k, ECCV 2022)",
    ),
    **{
        arch: ReidModelSpec(
            key=arch,
            family="osnet",
            model_id=arch,
            input_size=(256, 128),
            embed_dim=512,
            default_max_cosine_dist=0.32,
            description=f"OSNet ({arch}, MSMT17 ReID CNN baseline, ICCV 2019)",
        )
        for arch in OSNET_CONFIGS
    },
}


def sanitize_model_key(raw: str) -> str:
    """Turn an arbitrary model arch or filename into a filesystem-safe directory slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw.strip())
    return cleaned.strip("_.") or "custom_reid"


def resolve_model_dir(arch: str, weights_path: str | None, weights_dir: str | Path) -> tuple[str, Path]:
    """Resolve canonical `(model_key, model_directory)` for storing weights & model-scoped gallery."""
    if weights_path:
        p = Path(weights_path)
        key = sanitize_model_key(p.stem)
        # If weights already reside in a dedicated folder, store gallery alongside; else under weights_dir/reid/<key>
        if p.parent != Path(".") and p.parent.name == key:
            return key, p.parent
        return key, Path(weights_dir) / "reid" / key

    if arch.startswith("timm:"):
        key = sanitize_model_key(arch.split(":", 1)[1])
    else:
        key = sanitize_model_key(arch)
    return key, Path(weights_dir) / "reid" / key


class _NormalizedEncoderWrapper(nn.Module):
    """Wraps a `timm` encoder to guarantee 2-D `(B, D)` L2-normalized embedding outputs."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        if out.ndim > 2:
            out = out.mean(dim=tuple(range(2, out.ndim)))
        return F.normalize(out, p=2, dim=1)


def build_reid_backbone(
    arch: str,
    weights_path: str | None,
    pretrained: bool,
    model_dir: Path,
) -> tuple[nn.Module, tuple[int, int], int, tuple[float, float, float], tuple[float, float, float], float]:
    """Construct a PyTorch ReID encoder and return its exact preprocessing & geometry metadata.

    Returns:
        (model, input_hw, embed_dim, mean_rgb, std_rgb, recommended_max_cosine_dist)
    """
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Built-in OSNet family
    if arch in OSNET_CONFIGS:
        spec = REID_MODEL_REGISTRY[arch]
        osnet = build_osnet(
            arch=arch,
            weights_path=weights_path,
            pretrained=pretrained,
            cache_dir=model_dir,
        )
        return (
            osnet,
            spec.input_size,
            spec.embed_dim,
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
            spec.default_max_cosine_dist,
        )

    # 2. Distilled foundation models via `timm` (preset or `timm:<hf_model_id>`)
    import timm

    if arch in REID_MODEL_REGISTRY:
        spec = REID_MODEL_REGISTRY[arch]
        timm_id = spec.model_id
        timm_kwargs = dict(spec.timm_kwargs)
        input_hw = spec.input_size
        rec_dist = spec.default_max_cosine_dist
        do_reparam = spec.reparameterize
    elif arch.startswith("timm:"):
        timm_id = arch.split(":", 1)[1].strip()
        timm_kwargs = {"num_classes": 0}
        input_hw = (224, 224)
        rec_dist = 0.32
        do_reparam = False
    else:
        supported = ", ".join(REID_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown ReID model '{arch}'. Choose from [{supported}] or pass 'timm:<model_name>'."
        )

    backbone = timm.create_model(
        timm_id,
        pretrained=bool(pretrained and not weights_path),
        checkpoint_path=weights_path or "",
        cache_dir=str(model_dir),
        **timm_kwargs,
    )
    backbone.eval()
    if do_reparam:
        from timm.utils import reparameterize_model

        backbone = reparameterize_model(backbone)

    pcfg = getattr(backbone, "pretrained_cfg", {}) or {}
    if arch.startswith("timm:") and "input_size" in pcfg:
        isz = pcfg["input_size"]
        if len(isz) == 3:
            input_hw = (int(isz[1]), int(isz[2]))

    mean = tuple(float(v) for v in pcfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in pcfg.get("std", (0.229, 0.224, 0.225)))

    # Probe exact output dimension once on CPU with a 1-sample dummy tensor
    with torch.no_grad():
        dummy = torch.zeros(1, 3, input_hw[0], input_hw[1])
        wrapped = _NormalizedEncoderWrapper(backbone).eval()
        embed_dim = int(wrapped(dummy).shape[-1])

    return wrapped, input_hw, embed_dim, mean, std, rec_dist  # type: ignore[return-value]
