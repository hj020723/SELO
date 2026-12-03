"""Local gram-space CKA loss (centering-only) for stage3 alignment."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def center_token_set(tokens: torch.Tensor) -> torch.Tensor:
    # CKA centering on token axis: [B,N,C] -> [B,N,C]
    return tokens - tokens.mean(dim=1, keepdim=True)


def _l2_normalize_channelwise(feat: torch.Tensor, eps: float) -> torch.Tensor:
    channel_norm = feat.square().sum(dim=1, keepdim=True).sqrt().clamp_min(float(eps))
    return feat / channel_norm


def _build_ssm_divergence_map(student_feat: torch.Tensor, teacher_feat: torch.Tensor, eps: float) -> torch.Tensor:
    # cheap proxy of teacher-student structural mismatch using 4-neighbor cosine differences.
    student = _l2_normalize_channelwise(student_feat.detach().float(), eps=eps)
    teacher = _l2_normalize_channelwise(teacher_feat.detach().float(), eps=eps)

    student_cosine_x = (student[:, :, :, :-1] * student[:, :, :, 1:]).sum(dim=1)  # [B,H,W-1]
    teacher_cosine_x = (teacher[:, :, :, :-1] * teacher[:, :, :, 1:]).sum(dim=1)  # [B,H,W-1]
    student_cosine_y = (student[:, :, :-1, :] * student[:, :, 1:, :]).sum(dim=1)  # [B,H-1,W]
    teacher_cosine_y = (teacher[:, :, :-1, :] * teacher[:, :, 1:, :]).sum(dim=1)  # [B,H-1,W]

    student_cosine_x = F.pad(student_cosine_x, (0, 1, 0, 0), mode="constant", value=0.0)
    teacher_cosine_x = F.pad(teacher_cosine_x, (0, 1, 0, 0), mode="constant", value=0.0)
    student_cosine_y = F.pad(student_cosine_y, (0, 0, 0, 1), mode="constant", value=0.0)
    teacher_cosine_y = F.pad(teacher_cosine_y, (0, 0, 0, 1), mode="constant", value=0.0)
    return (teacher_cosine_x - student_cosine_x).abs() + (teacher_cosine_y - student_cosine_y).abs()


def _window_score_map_from_divergence(div_map: torch.Tensor, ws: int) -> torch.Tensor:
    # [B,H,W] -> [B,H-ws+1,W-ws+1]
    kernel = torch.ones((1, 1, int(ws), int(ws)), device=div_map.device, dtype=div_map.dtype)
    return F.conv2d(div_map.unsqueeze(1), kernel, stride=1, padding=0).squeeze(1)


def _window_index_to_box(lin_idx: int, w_win: int, ws: int) -> tuple[int, int, int, int]:
    y0 = int(lin_idx) // int(w_win)
    x0 = int(lin_idx) % int(w_win)
    return y0, x0, y0 + int(ws), x0 + int(ws)


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int], eps: float) -> float:
    ay0, ax0, ay1, ax1 = a
    by0, bx0, by1, bx1 = b
    iy0 = max(ay0, by0)
    ix0 = max(ax0, bx0)
    iy1 = min(ay1, by1)
    ix1 = min(ax1, bx1)
    intersection_height = max(0, iy1 - iy0)
    intersection_width = max(0, ix1 - ix0)
    intersection_area = float(intersection_height * intersection_width)
    area_a = float(max(0, ay1 - ay0) * max(0, ax1 - ax0))
    area_b = float(max(0, by1 - by0) * max(0, bx1 - bx0))
    union = max(float(eps), area_a + area_b - intersection_area)
    return intersection_area / union


def _select_windows_with_nms(
    score_map: torch.Tensor,
    *,
    ws: int,
    k: int,
    iou_thr: float,
    topm: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # score_map: [B,h_win,w_win]
    batch_size, _h_win, grid_width = score_map.shape
    num_candidates = int(score_map.shape[1] * score_map.shape[2])
    if num_candidates < int(k):
        raise RuntimeError(f"Not enough candidates for NMS sampling: num_all={num_candidates}, k={k}")

    topm = int(max(int(k), min(int(topm), num_candidates)))
    iou_threshold = float(iou_thr)

    all_boxes: list[torch.Tensor] = []
    all_indices: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    for batch_index in range(batch_size):
        flat_scores = score_map[batch_index].reshape(-1)
        ranked_indices = torch.argsort(flat_scores, descending=True)
        selected_indices: list[int] = []
        selected_boxes: list[tuple[int, int, int, int]] = []

        # Transfer the remaining candidates only if the top pool cannot fill all windows.
        for pool in (ranked_indices[:topm], ranked_indices[topm:]):
            for window_index in pool.tolist():
                candidate_box = _window_index_to_box(window_index, w_win=grid_width, ws=ws)
                if any(_box_iou(candidate_box, box, eps=eps) > iou_threshold for box in selected_boxes):
                    continue
                selected_indices.append(window_index)
                selected_boxes.append(candidate_box)
                if len(selected_indices) == k:
                    break
            if len(selected_indices) == k:
                break

        if len(selected_indices) != int(k):
            raise RuntimeError(
                "SSM-NMS sampler failed to return k windows under strict IoU threshold. "
                f"got={len(selected_indices)}, k={k}, iou_thr={iou_threshold}"
            )

        index_tensor = torch.tensor(selected_indices, device=score_map.device, dtype=torch.long)
        box_tensor = torch.tensor(selected_boxes, device=score_map.device, dtype=torch.long)
        score_tensor = torch.gather(flat_scores, dim=0, index=index_tensor)

        all_boxes.append(box_tensor)
        all_indices.append(index_tensor)
        all_scores.append(score_tensor)

    return (
        torch.stack(all_boxes, dim=0),
        torch.stack(all_indices, dim=0),
        torch.stack(all_scores, dim=0),
    )


def _window_geometry_stats(
    windows: torch.Tensor,
    *,
    h: int,
    w: int,
    eps: float,
) -> tuple[float, float, float]:
    # windows: [S,4] in (y0,x0,y1,x1)
    boxes = windows.detach().long().cpu().tolist()
    num_windows = len(boxes)
    if num_windows <= 1:
        iou_mean = 0.0
        iou_max = 0.0
    else:
        ious = []
        for i in range(num_windows):
            for j in range(i + 1, num_windows):
                ious.append(_box_iou(tuple(boxes[i]), tuple(boxes[j]), eps=eps))
        if ious:
            iou_mean = float(sum(ious) / len(ious))
            iou_max = float(max(ious))
        else:
            iou_mean = 0.0
            iou_max = 0.0

    coverage_mask = torch.zeros((int(h), int(w)), dtype=torch.bool, device=windows.device)
    for y0, x0, y1, x1 in boxes:
        coverage_mask[int(y0):int(y1), int(x0):int(x1)] = True
    coverage = float(coverage_mask.float().mean().item())
    return iou_mean, iou_max, coverage


def _extract_selected_windows(feat: torch.Tensor, window_size: int, selected_lin: torch.Tensor) -> torch.Tensor:
    # feat: [B,C,H,W], selected_lin: [B,S] -> [B,S,window_size^2,C]
    batch_size, channels, _h, _w = feat.shape
    tokens_per_window = int(window_size * window_size)
    unfolded = F.unfold(feat, kernel_size=window_size, stride=1)  # [B, C*ws2, L]
    expanded_indices = selected_lin.unsqueeze(1).expand(-1, unfolded.shape[1], -1)
    selected_windows = torch.gather(unfolded, dim=2, index=expanded_indices)  # [B, C*ws2, S]
    selected_windows = selected_windows.transpose(1, 2).reshape(batch_size, -1, channels, tokens_per_window).transpose(2, 3).contiguous()
    return selected_windows


def _compute_window_cka_stats(tokens_x: torch.Tensor, tokens_y: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # tokens_*: [B,S,N,C]
    batch_size, num_windows, num_tokens, channels_x = tokens_x.shape
    channels_y = tokens_y.shape[-1]
    x = tokens_x.reshape(batch_size * num_windows, num_tokens, channels_x)
    y = tokens_y.reshape(batch_size * num_windows, num_tokens, channels_y)

    # Keep numerics stable under AMP: perform Gram/denominator math in FP32.
    x = center_token_set(x).float()
    y = center_token_set(y).float()

    gram_x = x @ x.transpose(1, 2)  # [BS,N,N]
    gram_y = y @ y.transpose(1, 2)  # [BS,N,N]

    hsic = (gram_x * gram_y).sum(dim=(1, 2)).double()
    norm_x_squared = (gram_x * gram_x).sum(dim=(1, 2)).double()
    norm_y_squared = (gram_y * gram_y).sum(dim=(1, 2)).double()

    norm_x = torch.sqrt(norm_x_squared.clamp_min(float(eps)))
    norm_y = torch.sqrt(norm_y_squared.clamp_min(float(eps)))
    denominator = (norm_x * norm_y).clamp_min(float(eps))
    cka = (hsic / denominator).float().clamp(min=-1.0, max=1.0)
    return (
        cka.reshape(batch_size, num_windows),
        norm_x.reshape(batch_size, num_windows),
        norm_y.reshape(batch_size, num_windows),
        denominator.reshape(batch_size, num_windows),
    )


class Stage3CKALoss(nn.Module):
    def __init__(
        self,
        *,
        local_window_size: int = 16,
        local_windows_total: int = 10,
        local_windows_per_step: int = 10,
        boundary_ratio_local: float = 0.6,
        overfit_fixed_sampling: bool = False,
        nms_iou_thr: float = 0.2,
        nms_topm: int = 1024,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.local_window_size = int(local_window_size)
        self.local_windows_total = int(local_windows_total)
        self.local_windows_per_step = int(local_windows_per_step)
        self.boundary_ratio_local = float(boundary_ratio_local)  # kept for backward-compatible args.
        self.overfit_fixed_sampling = bool(overfit_fixed_sampling)
        self.nms_iou_thr = float(nms_iou_thr)
        self.nms_topm = int(nms_topm)
        self.eps = float(eps)
        self._fixed_windows: torch.Tensor | None = None
        self._fixed_use_win_idx: torch.Tensor | None = None

        if self.local_windows_total != 10 or self.local_windows_per_step != 10:
            raise ValueError(
                "This local-only trainer requires local_windows_total=10 and local_windows_per_step=10. "
                f"got total={self.local_windows_total}, per_step={self.local_windows_per_step}"
            )

    def forward(self, stage3_feat: torch.Tensor, dino_feat: torch.Tensor, *, global_step: int | None = None) -> dict[str, torch.Tensor]:
        del global_step  # kept only for call-site compatibility

        if stage3_feat.shape[-2:] != dino_feat.shape[-2:]:
            dino_feat = F.interpolate(dino_feat, size=stage3_feat.shape[-2:], mode="bilinear", align_corners=False)

        batch_size, _c, height, width = stage3_feat.shape
        window_size = int(self.local_window_size)
        if height < window_size or width < window_size:
            raise RuntimeError(f"Feature map too small for local_window_size={window_size}: got {(height, width)}")

        grid_height = height - window_size + 1
        grid_width = width - window_size + 1
        num_windows = int(grid_height * grid_width)
        required_windows = int(self.local_windows_total)
        if num_windows < required_windows:
            raise RuntimeError(
                f"Need at least {required_windows} sliding windows but got {num_windows}. "
                f"feature={(height, width)}, window_size={window_size}"
            )

        with torch.no_grad():
            divergence_map = _build_ssm_divergence_map(stage3_feat, dino_feat, eps=self.eps)  # [B,H,W]
            score_map = _window_score_map_from_divergence(divergence_map, ws=window_size)  # [B,h_win,w_win]

            if (
                self.overfit_fixed_sampling
                and self._fixed_windows is not None
                and self._fixed_use_win_idx is not None
                and self._fixed_windows.shape == (batch_size, required_windows, 4)
                and self._fixed_use_win_idx.shape == (batch_size, required_windows)
            ):
                windows = self._fixed_windows.to(device=stage3_feat.device)
                selected_indices = self._fixed_use_win_idx.to(device=stage3_feat.device)
                flat_scores = score_map.reshape(batch_size, -1)
                window_scores = torch.gather(flat_scores, dim=1, index=selected_indices)
            else:
                windows, selected_indices, window_scores = _select_windows_with_nms(
                    score_map,
                    ws=window_size,
                    k=required_windows,
                    iou_thr=self.nms_iou_thr,
                    topm=self.nms_topm,
                    eps=self.eps,
                )
                if self.overfit_fixed_sampling:
                    self._fixed_windows = windows.detach().cpu()
                    self._fixed_use_win_idx = selected_indices.detach().cpu()

        student_windows = _extract_selected_windows(stage3_feat, window_size, selected_indices)  # [B,10,ws2,Cx]
        teacher_windows = _extract_selected_windows(dino_feat, window_size, selected_indices)  # [B,10,ws2,Cy]

        cka_local_each, nx_each, ny_each, den_each = _compute_window_cka_stats(student_windows, teacher_windows, eps=self.eps)
        loss_local = (1.0 - cka_local_each).mean()

        with torch.no_grad():
            iou_mean_list = []
            iou_max_list = []
            coverage_list = []
            score_min_list = []
            score_median_list = []
            score_max_list = []
            for batch_index in range(batch_size):
                sample_mean_iou, sample_max_iou, sample_coverage = _window_geometry_stats(windows[batch_index], h=height, w=width, eps=self.eps)
                if sample_max_iou > (self.nms_iou_thr + 1e-6):
                    raise RuntimeError(
                        f"Window IoU constraint violated: max_iou={sample_max_iou:.6f}, "
                        f"threshold={self.nms_iou_thr:.6f}"
                    )
                sample_scores = window_scores[batch_index].float()
                iou_mean_list.append(sample_mean_iou)
                iou_max_list.append(sample_max_iou)
                coverage_list.append(sample_coverage)
                score_min_list.append(float(sample_scores.min().item()))
                score_median_list.append(float(torch.quantile(sample_scores, q=0.5).item()))
                score_max_list.append(float(sample_scores.max().item()))

            win_iou_mean = torch.tensor(iou_mean_list, device=stage3_feat.device, dtype=torch.float32).mean()
            win_iou_max = torch.tensor(iou_max_list, device=stage3_feat.device, dtype=torch.float32).mean()
            win_coverage_ratio = torch.tensor(coverage_list, device=stage3_feat.device, dtype=torch.float32).mean()
            win_score_min = torch.tensor(score_min_list, device=stage3_feat.device, dtype=torch.float32).mean()
            win_score_median = torch.tensor(score_median_list, device=stage3_feat.device, dtype=torch.float32).mean()
            win_score_max = torch.tensor(score_max_list, device=stage3_feat.device, dtype=torch.float32).mean()

        return {
            "loss_local": loss_local,
            "total_loss": loss_local,
            "cka_local": cka_local_each.mean().detach(),
            "div_map": divergence_map.detach(),
            "div_map_mean": divergence_map.detach().mean(),
            "num_local_windows": torch.tensor(float(selected_indices.shape[1]), device=stage3_feat.device),
            # Diagnostics (non-detached cka_local_each is required for per-window grad conflict checks).
            "cka_local_each": cka_local_each,
            "nx_each": nx_each.detach(),
            "ny_each": ny_each.detach(),
            "den_each": den_each.detach(),
            "use_win_idx": selected_indices.detach(),
            "h_win": torch.tensor(int(grid_height), device=stage3_feat.device),
            "w_win": torch.tensor(int(grid_width), device=stage3_feat.device),
            "windows_xyxy": windows.detach(),
            "window_scores_each": window_scores.detach(),
            "win_iou_mean": win_iou_mean.detach(),
            "win_iou_max": win_iou_max.detach(),
            "win_coverage_ratio": win_coverage_ratio.detach(),
            "win_score_min": win_score_min.detach(),
            "win_score_median": win_score_median.detach(),
            "win_score_max": win_score_max.detach(),
        }
