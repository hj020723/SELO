"""Local affinity KL distillation loss (kxk only, anchor sampling)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LocalAffinityKLLoss(nn.Module):
    def __init__(
        self,
        k: int = 7,
        tau: float = 0.1,
        anchors: int = 512,
        candidates: int | None = None,
        candidate_chunk: int = 512,
        kcenter_top_m: int = 0,
        per_image: bool = True,
    ):
        super().__init__()
        self.k = int(k)
        self.tau = float(tau)
        self.anchors = int(anchors)
        self.candidates = int(self.anchors if candidates is None else candidates)
        self.candidate_chunk = int(candidate_chunk)
        self.kcenter_top_m = int(kcenter_top_m)
        self.per_image = bool(per_image)

        radius = self.k // 2
        self._offsets: list[tuple[int, int]] = [
            (dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
        ]

    def _select_farthest_points(
        self,
        points_yx: torch.Tensor,
        first_index: int,
        k: int,
    ) -> torch.Tensor:
        # points_yx: [P,2] float32/float16, select indices (long) of size k
        point_count = int(points_yx.shape[0])
        k = int(k)
        if k >= point_count:
            return torch.arange(point_count, device=points_yx.device, dtype=torch.long)

        selected = torch.empty((k,), device=points_yx.device, dtype=torch.long)
        selected[0] = int(first_index)

        offsets = points_yx - points_yx[selected[0]].unsqueeze(0)  # [P,2]
        min_squared_distances = (offsets * offsets).sum(dim=1)  # [P]
        min_squared_distances[selected[0]] = -1.0

        for step in range(1, k):
            farthest_index = torch.argmax(min_squared_distances)
            selected[step] = farthest_index
            offsets = points_yx - points_yx[farthest_index].unsqueeze(0)
            squared_distances = (offsets * offsets).sum(dim=1)
            min_squared_distances = torch.minimum(min_squared_distances, squared_distances)
            min_squared_distances[farthest_index] = -1.0

        return selected

    def _sample_anchors(self, height: int, width: int, device: torch.device, count: int) -> torch.Tensor:
        radius = self.k // 2
        if height <= 2 * radius or width <= 2 * radius:
            raise RuntimeError(f"Feature map too small for k={self.k}: ({height},{width})")
        grid_height = height - 2 * radius
        grid_width = width - 2 * radius
        grid_size = grid_height * grid_width
        count = min(int(count), grid_size)
        anchor_indices = torch.randperm(grid_size, device=device)[:count]
        anchor_y = (anchor_indices // grid_width) + radius
        anchor_x = (anchor_indices % grid_width) + radius
        return torch.stack([anchor_y, anchor_x], dim=1)  # [M, 2], unique

    def _compute_local_similarity(
        self, normalized_features: torch.Tensor, anchors: torch.Tensor
    ) -> torch.Tensor:
        # normalized_features: [B, C, H, W] already normalized, anchors: [M, 2] (y, x)
        batch_size, _c, _h, _w = normalized_features.shape
        anchor_count = anchors.shape[0]
        window_area = len(self._offsets)

        anchor_y = anchors[:, 0]
        anchor_x = anchors[:, 1]
        anchor_features = normalized_features[:, :, anchor_y, anchor_x]  # [B, C, M]

        similarities = torch.empty(
            (batch_size, anchor_count, window_area), device=normalized_features.device, dtype=torch.float32
        )
        for offset_index, (dy, dx) in enumerate(self._offsets):
            neighbor_features = normalized_features[:, :, anchor_y + dy, anchor_x + dx]  # [B, C, M]
            similarities[:, :, offset_index] = (anchor_features * neighbor_features).sum(
                dim=1, dtype=torch.float32
            )
        return similarities  # [B, M, K]

    def _compute_per_image_similarity(
        self, normalized_features: torch.Tensor, anchors_yx: torch.Tensor
    ) -> torch.Tensor:
        # normalized_features: [B, C, H, W] already normalized
        # anchors_yx: [B, M, 2] (y, x) per image
        batch_size, channels, height, width = normalized_features.shape
        anchor_count = int(anchors_yx.shape[1])
        window_area = len(self._offsets)

        # Flatten spatial dims and gather using linear indices for each sample.
        flat_features = normalized_features.reshape(batch_size, channels, height * width)
        anchor_y = anchors_yx[:, :, 0]
        anchor_x = anchors_yx[:, :, 1]
        flat_indices = anchor_y * width + anchor_x  # [B, M]
        gather_indices = flat_indices.unsqueeze(1).expand(batch_size, channels, anchor_count)
        anchor_features = torch.gather(flat_features, dim=2, index=gather_indices)  # [B, C, M]

        similarities = torch.empty(
            (batch_size, anchor_count, window_area), device=normalized_features.device, dtype=torch.float32
        )
        for offset_index, (dy, dx) in enumerate(self._offsets):
            neighbor_y = anchor_y + dy
            neighbor_x = anchor_x + dx
            neighbor_indices = neighbor_y * width + neighbor_x
            neighbor_gather_indices = neighbor_indices.unsqueeze(1).expand(batch_size, channels, anchor_count)
            neighbor_features = torch.gather(flat_features, dim=2, index=neighbor_gather_indices)  # [B, C, M]
            similarities[:, :, offset_index] = (anchor_features * neighbor_features).sum(
                dim=1, dtype=torch.float32
            )
        return similarities  # [B, M, K]

    def _compute_candidate_entropy(
        self, teacher_norm: torch.Tensor, candidate_anchors: torch.Tensor
    ) -> torch.Tensor:
        # teacher_norm: [B, C, H, W] normalized, candidate_anchors: [M,2]
        batch_size = teacher_norm.shape[0]
        candidate_count = candidate_anchors.shape[0]
        chunk_size = max(1, int(self.candidate_chunk))
        candidate_entropy = torch.empty(
            (batch_size, candidate_count), device=teacher_norm.device, dtype=torch.float32
        )

        for start in range(0, candidate_count, chunk_size):
            end = min(candidate_count, start + chunk_size)
            similarities = self._compute_local_similarity(teacher_norm, candidate_anchors[start:end])
            similarities.div_(self.tau)
            probabilities = torch.softmax(similarities, dim=2)
            entropy = -(probabilities * (probabilities + 1e-6).log()).sum(dim=2)  # [B, M]
            candidate_entropy[:, start:end] = entropy

        return candidate_entropy

    def _select_shared_anchor_indices(
        self, mean_entropy: torch.Tensor, select_count: int, candidate_anchors: torch.Tensor
    ) -> torch.Tensor:
        # mean_entropy: [M]
        candidate_count = int(candidate_anchors.shape[0])
        k = min(int(select_count), candidate_count)
        if self.kcenter_top_m <= 0:
            return torch.topk(mean_entropy, k=k, largest=False).indices

        score = -mean_entropy
        pool_size = min(candidate_count, max(k, int(self.kcenter_top_m)))
        pool_indices = torch.topk(score, k=pool_size, largest=True).indices  # [pool_size]
        pool_anchors = candidate_anchors[pool_indices]  # [pool_size,2]

        # Greedy k-center (farthest point): first = best score, then farthest from current set.
        first_in_pool = 0  # topk is sorted: best score first
        selected_in_pool = self._select_farthest_points(pool_anchors.float(), first_index=first_in_pool, k=k)
        return pool_indices[selected_in_pool]

    def _select_per_image_anchor_indices(
        self, entropy_by_image: torch.Tensor, select_count: int, candidate_anchors: torch.Tensor
    ) -> torch.Tensor:
        # entropy_by_image: [B, M]
        batch_size, candidate_count = entropy_by_image.shape
        k = min(int(select_count), int(candidate_count))
        if self.kcenter_top_m <= 0:
            return torch.topk(entropy_by_image, k=k, largest=False, dim=1).indices  # [B,k]

        score = -entropy_by_image  # [B,M]
        pool_size = min(int(candidate_count), max(k, int(self.kcenter_top_m)))
        pool_indices = torch.topk(score, k=pool_size, largest=True, dim=1).indices  # [B,pool_size]
        selected_indices = torch.empty((batch_size, k), device=entropy_by_image.device, dtype=torch.long)

        # Greedy k-center independently per image. (B is small; loop is acceptable.)
        for batch_index in range(int(batch_size)):
            pool_anchors = candidate_anchors[pool_indices[batch_index]].float()  # [pool_size,2]
            selected_in_pool = self._select_farthest_points(pool_anchors, first_index=0, k=k)
            selected_indices[batch_index] = pool_indices[batch_index, selected_in_pool]

        return selected_indices  # [B,k]

    def forward(
        self,
        student: torch.Tensor,
        teacher: torch.Tensor,
        return_stats: bool = False,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict] | tuple[torch.Tensor, dict, dict]:
        if student.shape[-2:] != teacher.shape[-2:]:
            teacher = F.interpolate(teacher, size=student.shape[-2:], mode="bilinear", align_corners=False)

        batch_size, _, height, width = student.shape
        candidate_count = max(1, int(self.candidates))
        target_count = max(1, int(self.anchors))
        candidate_anchors = self._sample_anchors(height, width, student.device, count=candidate_count)

        candidate_entropy = None
        selected_indices = None
        with torch.no_grad():
            normalized_teacher = F.normalize(teacher, dim=1)
            need_entropy = return_debug or (candidate_anchors.shape[0] > target_count)
            if need_entropy:
                candidate_entropy = self._compute_candidate_entropy(
                    teacher_norm=normalized_teacher, candidate_anchors=candidate_anchors
                )  # [B,M]

            if candidate_anchors.shape[0] > target_count:
                assert candidate_entropy is not None
                if self.per_image:
                    selected_indices = self._select_per_image_anchor_indices(
                        entropy_by_image=candidate_entropy,
                        select_count=target_count,
                        candidate_anchors=candidate_anchors,
                    )  # [B,K]
                    anchors = candidate_anchors[selected_indices]  # [B,K,2]
                else:
                    mean_entropy = candidate_entropy.mean(dim=0)
                    selected_indices = self._select_shared_anchor_indices(
                        mean_entropy=mean_entropy,
                        select_count=target_count,
                        candidate_anchors=candidate_anchors,
                    )  # [K]
                    anchors = candidate_anchors[selected_indices]  # [K,2]
            else:
                anchors = candidate_anchors

        normalized_student = F.normalize(student, dim=1)
        similarity = (
            self._compute_per_image_similarity if anchors.ndim == 3 else self._compute_local_similarity
        )
        student_logits = similarity(normalized_student, anchors) / self.tau
        with torch.no_grad():
            teacher_logits = similarity(normalized_teacher, anchors) / self.tau

        # Symmetric KL to discourage degenerate (overly-uniform) student distributions:
        # 0.5 * KL(p_t || p_s) + 0.5 * KL(p_s || p_t)
        student_log_probs = F.log_softmax(student_logits, dim=2)
        with torch.no_grad():
            teacher_log_probs = F.log_softmax(teacher_logits, dim=2)
            teacher_probs = teacher_log_probs.exp()

        kl_teacher_to_student = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(
            dim=2
        )  # [B, M]
        student_probs = student_log_probs.exp()
        kl_student_to_teacher = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=2)  # [B, M]
        loss = 0.5 * (kl_teacher_to_student + kl_student_to_teacher)
        mean_loss = loss.mean()
        if (not return_stats) and (not return_debug):
            return mean_loss

        with torch.no_grad():
            window_area = int(self.k * self.k)
            anchor_count = int(anchors.shape[1]) if anchors.ndim == 3 else int(anchors.shape[0])
            radius = int(self.k // 2)
            grid_total = int(max(0, (height - 2 * radius) * (width - 2 * radius)))

            # Similarity (q@k) distribution stats before temperature scaling.
            student_similarity = (student_logits * float(self.tau)).detach().float()
            teacher_similarity = (teacher_logits * float(self.tau)).detach().float()
            stats = {
                "tau": float(self.tau),
                "grid_total": grid_total,
                "candidates_req": int(self.candidates),
                "anchors_req": int(self.anchors),
                "candidates": int(candidate_anchors.shape[0]),
                "anchors": anchor_count,
                "k2": window_area,
                "sim_s_mean": float(student_similarity.mean().item()),
                "sim_s_std": float(student_similarity.std(unbiased=False).item()),
                "sim_s_max": float(student_similarity.max().item()),
                "sim_t_mean": float(teacher_similarity.mean().item()),
                "sim_t_std": float(teacher_similarity.std(unbiased=False).item()),
                "sim_t_max": float(teacher_similarity.max().item()),
                "kl_t_s": float(kl_teacher_to_student.mean().item()),
                "kl_s_t": float(kl_student_to_teacher.mean().item()),
                "p_t_max": float(teacher_probs.max(dim=2).values.mean().item()),
                "p_t_ent": float(-(teacher_probs * (teacher_probs + 1e-6).log()).sum(dim=2).mean().item()),
                "p_s_max": float(student_probs.max(dim=2).values.mean().item()),
                "p_s_ent": float(-(student_probs * student_log_probs).sum(dim=2).mean().item()),
            }
        if not return_debug:
            return mean_loss, stats

        with torch.no_grad():
            assert candidate_entropy is not None

            # Unify shapes for consumers: selected_anchors always [B, M, 2], selected_ent always [B, M]
            if anchors.ndim == 2:
                batched_anchors = anchors.unsqueeze(0).expand(int(batch_size), -1, -1)
            else:
                batched_anchors = anchors

            if selected_indices is None:
                selected_entropy = candidate_entropy
            elif selected_indices.ndim == 1:
                selected_entropy = candidate_entropy[:, selected_indices]
            else:
                selected_entropy = candidate_entropy.gather(dim=1, index=selected_indices)

            debug = {
                "candidate_anchors": candidate_anchors.detach().cpu(),
                "candidate_ent": candidate_entropy.detach().cpu(),  # [B,M]
                "selected_anchors": batched_anchors.detach().cpu(),  # [B,K,2]
                "selected_ent": selected_entropy.detach().cpu(),  # [B,K]
                "hw": (int(height), int(width)),
                "per_image": bool(self.per_image),
            }
        return mean_loss, stats, debug
