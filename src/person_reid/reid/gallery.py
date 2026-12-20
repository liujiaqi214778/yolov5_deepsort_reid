"""Model-scoped Dynamic Open-Set Global Person ID Gallery with EMA updates & persistence logs.

Design principles:
- Person identity is governed strictly by visual appearance embeddings: when a heartbeat,
  split, crossing-exit, or ambiguity event re-queries an active track, a large feature shift
  (`cosine_dist > max_cosine_dist`) overrides the motion tracker and re-binds the track to
  the true matching identity (or allocates a new global `person_id`).
- Batch queries within the same frame are solved jointly via Hungarian assignment while
  masking out other active on-screen `person_id`s (same-frame conflict exclusion).
- Features are scoped to the active ReID model (`model_key` & `embed_dim`), automatically
  loaded from the model directory at startup and stored back on shutdown with explicit logs.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from person_reid.config import GalleryConfig


class PersonGallery:
    """Device-resident dynamic feature database mapping embeddings to global `person_id`s."""

    def __init__(
        self,
        cfg: GalleryConfig,
        device: torch.device,
        model_key: str = "custom",
        embed_dim: int | None = None,
        default_gallery_path: str | Path | None = None,
        default_max_cosine_dist: float = 0.32,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.model_key = model_key
        self.embed_dim = embed_dim
        self.max_cosine_dist = (
            float(cfg.max_cosine_dist)
            if cfg.max_cosine_dist is not None
            else float(default_max_cosine_dist)
        )

        init_dim = embed_dim if embed_dim is not None else 0
        self._features = torch.empty((0, init_dim), device=device, dtype=torch.float32)
        self._person_ids: list[int] = []
        self._last_seen_step: list[int] = []
        self._step = 0
        self._next_person_id = 1

        if cfg.gallery_path:
            self.resolved_path: Path | None = Path(cfg.gallery_path)
        elif cfg.persist_gallery and default_gallery_path is not None:
            self.resolved_path = Path(default_gallery_path)
        else:
            self.resolved_path = None

        if self.resolved_path is not None and (cfg.persist_gallery or cfg.gallery_path):
            if self.resolved_path.is_file():
                self.load(self.resolved_path)
            else:
                print(
                    f"[Gallery Load] No existing gallery at '{self.resolved_path}'; "
                    f"initialized empty gallery (model={self.model_key}, "
                    f"dim={self.embed_dim or 'dynamic'}, max_dist={self.max_cosine_dist:.2f})",
                    flush=True,
                )

    def __len__(self) -> int:
        return len(self._person_ids)

    @property
    def person_ids(self) -> list[int]:
        return list(self._person_ids)

    @torch.inference_mode()
    def assign_or_register(
        self,
        query_embeddings: torch.Tensor,
        excluded_person_ids: set[int] | None = None,
        allow_ema_mask: list[bool] | None = None,
    ) -> list[int]:
        """Match query embeddings jointly against available gallery prototypes or register new IDs.

        Args:
            query_embeddings: (K, D) L2-normalized float32 embeddings.
            excluded_person_ids: Set of `person_id`s already held by other non-queried tracks in frame.
            allow_ema_mask: Optional length-K boolean list; when False for item `i` (e.g., partially
                overlapped box), identity matching runs normally without mutating the gallery feature.

        Returns:
            List of assigned integer `person_id`s of length K.
        """
        num_q = len(query_embeddings)
        if num_q == 0:
            return []

        self._step += 1
        queries = F.normalize(query_embeddings.to(self.device, dtype=torch.float32), p=2, dim=1)
        if self.embed_dim is None:
            self.embed_dim = int(queries.shape[1])

        occupied = set(excluded_person_ids) if excluded_person_ids else set()
        avail_indices = [
            idx for idx, pid in enumerate(self._person_ids) if pid not in occupied
        ]

        assigned: list[int | None] = [None] * num_q

        # Joint optimal assignment across all K queries in this frame (solves simultaneous split swaps!)
        if avail_indices:
            avail_feats = self._features[avail_indices]  # (M_avail, D)
            dists = (1.0 - (queries @ avail_feats.T)).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(dists)
            for q_idx, a_col in zip(row_ind.tolist(), col_ind.tolist()):
                if float(dists[q_idx, a_col]) <= self.max_cosine_dist:
                    g_idx = avail_indices[a_col]
                    pid = self._person_ids[g_idx]
                    assigned[q_idx] = pid
                    occupied.add(pid)
                    if allow_ema_mask is None or allow_ema_mask[q_idx]:
                        self._ema_update(g_idx, queries[q_idx])
                    self._last_seen_step[g_idx] = self._step

        # Register unmatched queries sequentially (ensuring two identical new people still get distinct IDs)
        for q_idx in range(num_q):
            if assigned[q_idx] is not None:
                continue
            # Check if an earlier query in the same batch just registered an identical new person?
            # No: two queries in the SAME frame represent two physically distinct people on screen,
            # so every newly registered PID is added to `occupied` and cannot be reused in this frame!
            pid = self._register_new(queries[q_idx])
            occupied.add(pid)
            assigned[q_idx] = pid

        return [int(p) for p in assigned if p is not None]

    def _ema_update(self, idx: int, new_feat: torch.Tensor) -> None:
        m = self.cfg.ema_momentum
        if m >= 1.0:
            return
        blended = m * self._features[idx] + (1.0 - m) * new_feat
        self._features[idx] = F.normalize(blended, p=2, dim=0)

    def _register_new(self, feat_1d: torch.Tensor) -> int:
        pid = self._next_person_id
        self._next_person_id += 1
        feat_row = F.normalize(feat_1d.unsqueeze(0), p=2, dim=1)

        if len(self._person_ids) == 0:
            self._features = feat_row
            self._person_ids = [pid]
            self._last_seen_step = [self._step]
            return pid

        if len(self._person_ids) >= self.cfg.max_identities:
            lru_idx = int(np.argmin(self._last_seen_step))
            self._features[lru_idx] = feat_row[0]
            self._person_ids[lru_idx] = pid
            self._last_seen_step[lru_idx] = self._step
            return pid

        self._features = torch.cat([self._features, feat_row], dim=0)
        self._person_ids.append(pid)
        self._last_seen_step.append(self._step)
        return pid

    def save(self, path: str | Path | None = None) -> Path | None:
        """Persist gallery features, person IDs, and model metadata to `.npz` and print store log."""
        target_raw = path or self.resolved_path
        if target_raw is None:
            return None
        target = Path(target_raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        dim = int(self._features.shape[1]) if self._features.ndim == 2 and self._features.shape[1] > 0 else (self.embed_dim or 0)
        np.savez_compressed(
            target,
            features=self._features.detach().cpu().numpy(),
            person_ids=np.asarray(self._person_ids, dtype=np.int64),
            next_person_id=np.asarray([self._next_person_id], dtype=np.int64),
            model_key=np.asarray([self.model_key]),
            embed_dim=np.asarray([dim], dtype=np.int64),
        )
        print(
            f"[Gallery Store] Saved {len(self._person_ids)} person identities "
            f"(model={self.model_key}, dim={dim}) to '{target}'",
            flush=True,
        )
        return target

    def load(self, path: str | Path) -> bool:
        """Load gallery features from `.npz`, validating model/dimension compatibility and logging."""
        src = Path(path)
        data = np.load(src, allow_pickle=False)
        feats = data["features"].astype(np.float32)
        pids = data["person_ids"].astype(np.int64).tolist()
        file_model = str(data["model_key"][0]) if "model_key" in data else "unknown"
        file_dim = int(data["embed_dim"][0]) if "embed_dim" in data else (int(feats.shape[1]) if feats.ndim == 2 else 0)

        if self.embed_dim is not None and file_dim > 0 and file_dim != self.embed_dim:
            print(
                f"[Gallery Load] Skipped incompatible gallery at '{src}' "
                f"(stored model={file_model}, dim={file_dim} != active model={self.model_key}, dim={self.embed_dim}); "
                f"starting with empty gallery.",
                flush=True,
            )
            return False

        if file_model not in ("unknown", self.model_key) and self.model_key != "custom":
            print(
                f"[Gallery Load] Skipped gallery from different model at '{src}' "
                f"(stored model={file_model} != active model={self.model_key}); "
                f"starting with empty gallery.",
                flush=True,
            )
            return False

        if len(pids) > 0:
            self._features = F.normalize(torch.from_numpy(feats).to(self.device), p=2, dim=1)
            self._person_ids = pids
            self._last_seen_step = [0] * len(pids)
            if self.embed_dim is None:
                self.embed_dim = int(self._features.shape[1])
            if "next_person_id" in data:
                self._next_person_id = int(data["next_person_id"][0])
            else:
                self._next_person_id = max(pids) + 1
        print(
            f"[Gallery Load] Loaded {len(self._person_ids)} person identities "
            f"(model={self.model_key}, dim={self.embed_dim or file_dim}) from '{src}'",
            flush=True,
        )
        return True
