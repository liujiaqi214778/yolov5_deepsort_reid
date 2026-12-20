"""Dynamic Open-Set Global Person ID Gallery with conflict-free retrieval & EMA updates.

Capabilities:
- Cosine distance retrieval over L2-normalized appearance prototypes on device.
- Same-frame conflict exclusion: active `person_id`s already visible in the current frame
  are masked out so two simultaneous persons can never share an ID.
- Exponential Moving Average (EMA) prototype update to adapt gradually to pose/lighting changes.
- Dynamic open-set ID expansion with LRU eviction when exceeding `max_identities`.
- Persistent `.npz` save & load across camera sessions.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from person_reid.config import GalleryConfig


class PersonGallery:
    """Device-resident dynamic feature database mapping embeddings to global `person_id`s."""

    def __init__(self, cfg: GalleryConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._features = torch.empty((0, 0), device=device, dtype=torch.float32)
        self._person_ids: list[int] = []
        self._last_seen_step: list[int] = []
        self._step = 0
        self._next_person_id = 1

        if cfg.gallery_path and Path(cfg.gallery_path).is_file():
            self.load(cfg.gallery_path)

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
    ) -> list[int]:
        """Match each query embedding to an existing global `person_id` or allocate a new one.

        Args:
            query_embeddings: (K, D) L2-normalized float32 embeddings.
            excluded_person_ids: Set of `person_id`s already active in the current frame.
                Updated greedily across the batch so two queries in the same frame also never collide.

        Returns:
            List of assigned integer `person_id`s of length K.
        """
        if len(query_embeddings) == 0:
            return []

        self._step += 1
        queries = F.normalize(query_embeddings.to(self.device, dtype=torch.float32), p=2, dim=1)
        occupied = set(excluded_person_ids) if excluded_person_ids else set()
        assigned_ids: list[int] = []

        for i in range(queries.shape[0]):
            q = queries[i]  # (D,)
            matched_idx = self._search_single(q, occupied)
            if matched_idx >= 0:
                pid = self._person_ids[matched_idx]
                self._ema_update(matched_idx, q)
                self._last_seen_step[matched_idx] = self._step
            else:
                pid = self._register_new(q)

            occupied.add(pid)
            assigned_ids.append(pid)

        return assigned_ids

    def _search_single(self, query_1d: torch.Tensor, occupied: set[int]) -> int:
        if len(self._person_ids) == 0:
            return -1

        # Cosine distance = 1 - dot(q, G^T) since both are L2-normalized
        sims = torch.mv(self._features, query_1d)
        dists = 1.0 - sims

        if occupied:
            mask = [idx for idx, pid in enumerate(self._person_ids) if pid in occupied]
            if mask:
                dists[mask] = float("inf")

        min_dist, best_idx_t = torch.min(dists, dim=0)
        if float(min_dist.item()) <= self.cfg.max_cosine_dist:
            return int(best_idx_t.item())
        return -1

    def _ema_update(self, idx: int, new_feat: torch.Tensor) -> None:
        m = self.cfg.ema_momentum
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
            # Evict least-recently-seen identity
            lru_idx = int(np.argmin(self._last_seen_step))
            self._features[lru_idx] = feat_row[0]
            self._person_ids[lru_idx] = pid
            self._last_seen_step[lru_idx] = self._step
            return pid

        self._features = torch.cat([self._features, feat_row], dim=0)
        self._person_ids.append(pid)
        self._last_seen_step.append(self._step)
        return pid

    def save(self, path: str | Path | None = None) -> None:
        """Persist gallery features and person IDs to a compressed `.npz` file."""
        target = Path(path or self.cfg.gallery_path or "")
        if not str(target):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            features=self._features.detach().cpu().numpy(),
            person_ids=np.asarray(self._person_ids, dtype=np.int64),
            next_person_id=np.asarray([self._next_person_id], dtype=np.int64),
        )

    def load(self, path: str | Path) -> None:
        """Load gallery features and person IDs from a `.npz` file."""
        data = np.load(path)
        feats = data["features"].astype(np.float32)
        pids = data["person_ids"].astype(np.int64).tolist()
        if len(pids) > 0:
            self._features = F.normalize(
                torch.from_numpy(feats).to(self.device), p=2, dim=1
            )
            self._person_ids = pids
            self._last_seen_step = [0] * len(pids)
            if "next_person_id" in data:
                self._next_person_id = int(data["next_person_id"][0])
            else:
                self._next_person_id = max(pids) + 1
