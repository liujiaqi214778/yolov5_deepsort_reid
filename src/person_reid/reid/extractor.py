"""GPU-resident RoI feature extractor supporting distilled foundation models, OSNet, and ONNX.

Instead of slicing boxes on CPU with `cv2.resize` in a Python loop, this extractor
uploads the frame once (when ReID is actually triggered), crops and resizes all
target person boxes simultaneously via `torchvision.ops.roi_align`, normalizes
with the active model's exact statistics, and runs a single batched forward pass.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from person_reid.config import ReidConfig, supports_fp16
from person_reid.reid.models import build_reid_backbone, resolve_model_dir


class ReidExtractor:
    """Device-accelerated person appearance embedding extractor."""

    def __init__(self, cfg: ReidConfig, device: torch.device, half: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.use_half = bool(half and supports_fp16(device))

        self.model_key, self.model_dir = resolve_model_dir(
            arch=cfg.arch,
            weights_path=cfg.weights_path,
            weights_dir=cfg.weights_dir,
        )
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self._backend = "torch"
        self._ort_session = None
        self.model: torch.nn.Module | None = None
        self.embed_dim = 512
        self.recommended_max_cosine_dist = 0.32
        mean_rgb = (0.485, 0.456, 0.406)
        std_rgb = (0.229, 0.224, 0.225)
        default_hw = (256, 128)

        weights_suffix = Path(cfg.weights_path).suffix.lower() if cfg.weights_path else ""
        if weights_suffix == ".onnx":
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device.type == "cuda"
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(cfg.weights_path, providers=providers)
            self._backend = "onnx"
            inp_shape = self._ort_session.get_inputs()[0].shape
            if len(inp_shape) == 4 and isinstance(inp_shape[2], int) and isinstance(inp_shape[3], int):
                default_hw = (int(inp_shape[2]), int(inp_shape[3]))
            out_shape = self._ort_session.get_outputs()[0].shape
            if len(out_shape) >= 2 and isinstance(out_shape[-1], int):
                self.embed_dim = int(out_shape[-1])
        elif weights_suffix in (".ts", ".torchscript") or (
            cfg.weights_path and cfg.weights_path.endswith(".jit.pt")
        ):
            if not hasattr(torch.jit, "load"):
                raise RuntimeError(
                    f"TorchScript weights '{cfg.weights_path}' cannot be loaded: "
                    f"PyTorch {torch.__version__} has removed torch.jit. Export the ReID model "
                    f"to .onnx (or use a .pth checkpoint) instead."
                )
            self.model = torch.jit.load(cfg.weights_path, map_location=device)
            self.model.eval()
            if self.use_half:
                self.model.half()
        else:
            (
                backbone,
                default_hw,
                self.embed_dim,
                mean_rgb,
                std_rgb,
                self.recommended_max_cosine_dist,
            ) = build_reid_backbone(
                arch=cfg.arch,
                weights_path=cfg.weights_path,
                pretrained=cfg.pretrained,
                model_dir=self.model_dir,
            )
            self.model = backbone.to(device)
            if self.use_half:
                self.model.half()

        out_h = cfg.input_height if cfg.input_height is not None else default_hw[0]
        out_w = cfg.input_width if cfg.input_width is not None else default_hw[1]
        self.out_size = (int(out_h), int(out_w))

        dtype = torch.float16 if self.use_half else torch.float32
        self._mean = torch.tensor(mean_rgb, device=device, dtype=dtype).view(1, 3, 1, 1)
        self._std = torch.tensor(std_rgb, device=device, dtype=dtype).view(1, 3, 1, 1)

    @property
    def default_gallery_path(self) -> Path:
        """Canonical gallery file path inside this ReID model's own directory."""
        return self.model_dir / "gallery.npz"

    @torch.inference_mode()
    def extract(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> torch.Tensor:
        """Crop, resize, normalize via `roi_align`, and return (K, D) L2-normalized embeddings."""
        if len(boxes_xyxy) == 0:
            return torch.empty((0, self.embed_dim), device=self.device, dtype=torch.float32)

        frame_t = torch.from_numpy(frame_bgr).to(self.device, non_blocking=True)
        frame_rgb = frame_t[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0

        boxes_t = torch.as_tensor(boxes_xyxy, device=self.device, dtype=torch.float32)
        batch_col = torch.zeros((boxes_t.shape[0], 1), device=self.device, dtype=torch.float32)
        rois = torch.cat([batch_col, boxes_t], dim=1)

        if self.device.type == "mps":
            crops = roi_align(
                frame_rgb.cpu(), rois.cpu(), output_size=self.out_size, spatial_scale=1.0, aligned=True
            ).to(self.device)
        else:
            crops = roi_align(
                frame_rgb, rois, output_size=self.out_size, spatial_scale=1.0, aligned=True
            )

        if self.use_half:
            crops = crops.half()
        crops = (crops - self._mean) / self._std

        if self._backend == "onnx" and self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            out = self._ort_session.run(None, {inp_name: crops.float().cpu().numpy()})[0]
            feats = torch.from_numpy(out).to(self.device, dtype=torch.float32)
        else:
            assert self.model is not None
            feats = self.model(crops).to(torch.float32)

        return F.normalize(feats, p=2, dim=1)
