"""Minimalist self-contained OSNet (Omni-Scale Network) for Person Re-Identification.

Reference:
    Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification", ICCV 2019.
    State-dict layout matches `KaiyangZhou/deep-person-reid` (`torchreid.models.osnet`)
    for direct compatibility with official pre-trained ReID checkpoints.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

OSNET_CONFIGS: dict[str, list[int]] = {
    "osnet_x1_0": [64, 256, 384, 512],
    "osnet_x0_75": [48, 192, 288, 384],
    "osnet_x0_5": [32, 128, 192, 256],
    "osnet_x0_25": [16, 64, 96, 128],
}

# Official HuggingFace weights hosted by OSNet author Kaiyang Zhou (MSMT17 ReID first, ImageNet fallback)
OSNET_PRETRAINED_URLS: dict[str, list[str]] = {
    "osnet_x1_0": [
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x1_0_imagenet.pth",
    ],
    "osnet_x0_75": [
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_75_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_75_imagenet.pth",
    ],
    "osnet_x0_5": [
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_5_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_5_imagenet.pth",
    ],
    "osnet_x0_25": [
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth",
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x0_25_imagenet.pth",
    ],
}

# SHA-256 of each official checkpoint (keyed by its cache file name). The official files are
# legacy pre-PyTorch-1.6 pickles, which `weights_only=True` refuses to load; they may only be
# unpickled after their content matches one of these pinned hashes.
OSNET_PRETRAINED_SHA256: dict[str, str] = {
    "osnet_x1_0_msmt17.pth": "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727",
    "osnet_x1_0_imagenet.pth": "fe2d63f9157c28a4a8d8ca29bec12d5b2988ac0346d712025789ea9174968e79",
    "osnet_x0_75_msmt17.pth": "9dcf5893a39e8a0d8988be1b106b27cbbc9c3b0756d14f2bf63ee2d9a0b89b96",
    "osnet_x0_75_imagenet.pth": "37add23d2ebc7a22584203d6c22976fdda0f7f29c7b7d79257ac22ae20aec809",
    "osnet_x0_5_msmt17.pth": "e96cbd20ee9cc3c6dcc0e8f4fbba8c8069d47647a5a96a59ce381fb785c54f68",
    "osnet_x0_5_imagenet.pth": "f10ea9e26ee55b1a65cee3c6e88aa1ae105fe981af3e37692fa68a72fc64bf8e",
    "osnet_x0_25_msmt17.pth": "cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18",
    "osnet_x0_25_imagenet.pth": "f54941a66bad4ddd07f2907f498c810ce639ce7a1abeaf2a151f8da118d84693",
}


class ConvLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            groups=groups,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, 1, stride=stride, padding=0, bias=False, groups=groups
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False, groups=out_channels
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Unified aggregation gate (AG) generating dynamic multi-scale channel weights."""

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(1, in_channels // reduction)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, mid, kernel_size=1, bias=True, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, in_channels, kernel_size=1, bias=True, padding=0)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.global_avgpool(x)
        w = self.relu(self.fc1(w))
        w = self.gate_activation(self.fc2(w))
        return x * w


class OSBlock(nn.Module):
    """Omni-scale residual bottleneck block with 4 receptive-field streams."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4) -> None:
        super().__init__()
        mid = out_channels // bottleneck_reduction
        self.conv1 = Conv1x1(in_channels, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(LightConv3x3(mid, mid), LightConv3x3(mid, mid))
        self.conv2c = nn.Sequential(
            LightConv3x3(mid, mid), LightConv3x3(mid, mid), LightConv3x3(mid, mid)
        )
        self.conv2d = nn.Sequential(
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
        )
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, out_channels)
        self.downsample = (
            Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        x1 = self.conv1(x)
        x2 = (
            self.gate(self.conv2a(x1))
            + self.gate(self.conv2b(x1))
            + self.gate(self.conv2c(x1))
            + self.gate(self.conv2d(x1))
        )
        out = self.conv3(x2) + identity
        return F.relu(out, inplace=True)


class OSNet(nn.Module):
    """Inference-focused OSNet outputting L2-normalized 512-D embeddings."""

    def __init__(self, blocks_per_stage: list[int], channels: list[int], feature_dim: int = 512) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(blocks_per_stage[0], channels[0], channels[1], reduce_spatial=True)
        self.conv3 = self._make_layer(blocks_per_stage[1], channels[1], channels[2], reduce_spatial=True)
        self.conv4 = self._make_layer(blocks_per_stage[2], channels[2], channels[3], reduce_spatial=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _make_layer(
        num_blocks: int, in_channels: int, out_channels: int, reduce_spatial: bool
    ) -> nn.Sequential:
        layers: list[nn.Module] = [OSBlock(in_channels, out_channels)]
        for _ in range(1, num_blocks):
            layers.append(OSBlock(out_channels, out_channels))
        if reduce_spatial:
            layers.append(nn.Sequential(Conv1x1(out_channels, out_channels), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        x = self.conv4(self.conv3(self.conv2(x)))
        x = self.global_avgpool(self.conv5(x))
        v = x.flatten(1)
        v = self.fc(v)
        return F.normalize(v, p=2, dim=1)


def _clean_state_dict(raw_ckpt: dict) -> dict[str, torch.Tensor]:
    state_dict = raw_ckpt.get("state_dict", raw_ckpt)
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        key = k[7:] if k.startswith("module.") else k
        if key.startswith("classifier."):
            continue
        cleaned[key] = v
    return cleaned


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(path: str | Path, trusted_legacy: bool) -> dict:
    """Load a checkpoint, falling back to full unpickling only for trusted legacy files."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if not trusted_legacy:
            raise RuntimeError(
                f"'{path}' is a legacy (pre-PyTorch-1.6) checkpoint that requires "
                f"weights_only=False. Its content does not match a known official OSNet "
                f"checkpoint; re-save it with torch.save or pass it via --reid-weights."
            ) from None
        return torch.load(path, map_location="cpu", weights_only=False)


def build_osnet(
    arch: str = "osnet_x1_0",
    weights_path: str | None = None,
    pretrained: bool = True,
    cache_dir: str | Path = "weights",
) -> OSNet:
    """Build an OSNet backbone and load local or HuggingFace pre-trained ReID weights."""
    if arch not in OSNET_CONFIGS:
        raise ValueError(f"Unsupported OSNet arch '{arch}'. Choose from {list(OSNET_CONFIGS)}")

    model = OSNet(blocks_per_stage=[2, 2, 2], channels=OSNET_CONFIGS[arch], feature_dim=512)

    if weights_path:
        # User-supplied local file: the user chose to trust it.
        ckpt = _load_checkpoint(weights_path, trusted_legacy=True)
        model.load_state_dict(_clean_state_dict(ckpt), strict=False)
    elif pretrained:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        loaded = False
        errors: list[str] = []
        for idx, url in enumerate(OSNET_PRETRAINED_URLS[arch]):
            tag = "msmt17" if idx == 0 else "imagenet"
            fname = f"{arch}_{tag}.pth"
            try:
                fpath = cache_path / fname
                if not fpath.is_file() or _sha256(fpath) != OSNET_PRETRAINED_SHA256[fname]:
                    torch.hub.download_url_to_file(url, str(fpath))
                trusted = _sha256(fpath) == OSNET_PRETRAINED_SHA256[fname]
                ckpt = _load_checkpoint(fpath, trusted_legacy=trusted)
                model.load_state_dict(_clean_state_dict(ckpt), strict=False)
                loaded = True
                break
            except Exception as e:
                errors.append(f"{fname}: {e}")
        if not loaded:
            raise RuntimeError(
                f"Could not load pre-trained weights for {arch}:\n  " + "\n  ".join(errors)
                + "\nProvide local weights via --reid-weights."
            )

    model.eval()
    return model
