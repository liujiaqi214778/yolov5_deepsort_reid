"""GPU-resident RoI feature extractor eliminating CPU crop/resize round-trips.

Instead of slicing boxes on CPU with `cv2.resize` in a Python loop, this extractor
uploads the frame once (when ReID is actually triggered), crops and resizes all
target person boxes simultaneously in device memory via `torchvision.ops.roi_align`,
normalizes with ImageNet statistics, and runs a single batched forward pass.

Supported backends:
- Built-in PyTorch `OSNet` (`osnet_x0_25` .. `osnet_x1_0`) or custom `.pth`
- Exported TorchScript (`.ts`, `.torchscript`, `.jit.pt`)
- Exported ONNX (`.onnx`, requires optional `onnxruntime`)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

from person_reid.config import ReidConfig
from person_reid.reid.osnet import build_osnet


class ReidExtractor:
    """Device-accelerated person appearance embedding extractor."""

    def __init__(self, cfg: ReidConfig, device: torch.device, half: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.use_half = bool(half and device.type == "cuda")
        self.out_size = (cfg.input_height, cfg.input_width)

        self._backend = "torch"
        self._ort_session = None
        self.model: torch.nn.Module | None = None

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
        elif weights_suffix in (".ts", ".torchscript") or (
            cfg.weights_path and cfg.weights_path.endswith(".jit.pt")
        ):
            if not hasattr(torch.jit, "load"):
                # PyTorch 2.16 removed TorchScript (torch.jit.load/script/trace).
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
            self.model = build_osnet(
                arch=cfg.arch,
                weights_path=cfg.weights_path,
                pretrained=cfg.pretrained,
            ).to(device)
            if self.use_half:
                self.model.half()

        dtype = torch.float16 if self.use_half else torch.float32
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype).view(1, 3, 1, 1)

    @torch.inference_mode()
    def extract(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> torch.Tensor:
        """Crop, resize, normalize on device via `roi_align`, and return (K, D) L2 embeddings."""
        if len(boxes_xyxy) == 0:
            return torch.empty((0, 512), device=self.device, dtype=torch.float32)

        # Upload HWC BGR uint8 -> 1CHW RGB float32 in [0, 1] directly on target device
        frame_t = torch.from_numpy(frame_bgr).to(self.device, non_blocking=True)
        # BGR -> RGB via index flip on device, permute to NCHW
        frame_rgb = frame_t[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0

        # Build RoI tensor: [batch_idx=0, x1, y1, x2, y2]
        boxes_t = torch.as_tensor(boxes_xyxy, device=self.device, dtype=torch.float32)
        batch_col = torch.zeros((boxes_t.shape[0], 1), device=self.device, dtype=torch.float32)
        rois = torch.cat([batch_col, boxes_t], dim=1)

        # Fused device-side bilinear crop & resize -> (K, 3, H, W)
        # Note: MPS fallback safe — roi_align runs on CUDA/CPU natively; fall back cleanly if needed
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
