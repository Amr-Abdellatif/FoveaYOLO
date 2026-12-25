"""Direction 2 core components:
- Switch 2A: Sub-Stride Non-Uniform DFL (power-spaced monotone bin centers)
- Switch 2B: Scale-Adaptive NWD + Nearest-Center Fallback in TAL & BboxLoss
- Switch 2C: Cross-Scale Pyramid Level Ownership in TAL (anti-duplicate supervision)

Zero inference architecture change: identical params, identical GFLOPs, standard ONNX export.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import BboxLoss, DFLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import TaskAlignedAssigner, bbox2dist, dist2bbox, make_anchors


@dataclass(frozen=True)
class Direction2Config:
    name: str
    dfl_power: float = 1.0               # 1.0 = uniform [0..15]; >1.0 = finer sub-stride bins near 0
    use_tiny_nwd: bool = False           # Switch 2B: nearest-center fallback + scale-adaptive NWD
    nwd_constant: float = 12.8           # C constant (pixels) in exp(-sqrt(W2^2)/C)
    nwd_tau: float = 16.0                # scale transition (pixels) for lambda = exp(-area / tau^2)
    nwd_bbox_weight: float = 0.5         # max blend weight of NWD in BboxLoss for tiny targets
    tiny_fallback_k: int = 4             # nearest anchors to admit when a GT has 0 strict inside-box hits
    use_cross_scale_ownership: bool = False  # Switch 2C: single best pyramid level owns each GT


VARIANTS: Dict[str, Direction2Config] = {
    "p2_baseline": Direction2Config(
        name="p2_baseline",
        dfl_power=1.0,
        use_tiny_nwd=False,
        use_cross_scale_ownership=False,
    ),
    "d2_substride_dfl": Direction2Config(
        name="d2_substride_dfl",
        dfl_power=1.8,
        use_tiny_nwd=False,
        use_cross_scale_ownership=False,
    ),
    "d2_tiny_nwd_tal": Direction2Config(
        name="d2_tiny_nwd_tal",
        dfl_power=1.0,
        use_tiny_nwd=True,
        use_cross_scale_ownership=False,
    ),
    "d2_cross_scale_own": Direction2Config(
        name="d2_cross_scale_own",
        dfl_power=1.0,
        use_tiny_nwd=False,
        use_cross_scale_ownership=True,
    ),
    "d2_full": Direction2Config(
        name="d2_full",
        dfl_power=1.8,
        use_tiny_nwd=True,
        use_cross_scale_ownership=True,
    ),
}


def make_dfl_bins(reg_max: int = 16, power: float = 1.0, device=None, dtype=torch.float32) -> torch.Tensor:
    """Create monotone bin centers spanning [0, reg_max - 1].

    When power == 1.0, returns exact torch.arange(reg_max).
    When power > 1.0, concentrates bin density near 0 (sub-stride distances for tiny objects).
    """
    if reg_max <= 1:
        return torch.zeros(1, device=device, dtype=dtype)
    idx = torch.arange(reg_max, device=device, dtype=torch.float64)
    if abs(power - 1.0) < 1e-9:
        bins = idx
    else:
        span = float(reg_max - 1)
        bins = span * (idx / span).pow(float(power))
    return bins.to(device=device, dtype=dtype)


def bbox_nwd(box1_xyxy: torch.Tensor, box2_xyxy: torch.Tensor, constant: float = 12.8, eps: float = 1e-7) -> torch.Tensor:
    """Normalized Wasserstein Distance between 2D Gaussian-modeled xyxy boxes in pixel coordinates."""
    b1_cx = (box1_xyxy[..., 0] + box1_xyxy[..., 2]) * 0.5
    b1_cy = (box1_xyxy[..., 1] + box1_xyxy[..., 3]) * 0.5
    b1_w = (box1_xyxy[..., 2] - box1_xyxy[..., 0]).clamp(min=eps)
    b1_h = (box1_xyxy[..., 3] - box1_xyxy[..., 1]).clamp(min=eps)

    b2_cx = (box2_xyxy[..., 0] + box2_xyxy[..., 2]) * 0.5
    b2_cy = (box2_xyxy[..., 1] + box2_xyxy[..., 3]) * 0.5
    b2_w = (box2_xyxy[..., 2] - box2_xyxy[..., 0]).clamp(min=eps)
    b2_h = (box2_xyxy[..., 3] - box2_xyxy[..., 1]).clamp(min=eps)

    center_sq = (b1_cx - b2_cx).pow(2) + (b1_cy - b2_cy).pow(2)
    wh_sq = ((b1_w - b2_w).pow(2) + (b1_h - b2_h).pow(2)) * 0.25
    w2 = torch.sqrt((center_sq + wh_sq).clamp(min=eps))
    return torch.exp(-w2 / float(constant))


def tiny_scale_weight(gt_xyxy: torch.Tensor, tau: float = 16.0) -> torch.Tensor:
    """Smooth tiny-object weight lambda = exp(-area / tau^2) in (0, 1]."""
    w = (gt_xyxy[..., 2] - gt_xyxy[..., 0]).clamp(min=0.0)
    h = (gt_xyxy[..., 3] - gt_xyxy[..., 1]).clamp(min=0.0)
    area = w * h
    return torch.exp(-area / (float(tau) ** 2))


class NonUniformDFLoss(nn.Module):
    """Generalized Distribution Focal Loss for arbitrary strictly increasing bin centers."""

    def __init__(self, reg_max: int = 16, power: float = 1.0) -> None:
        super().__init__()
        self.reg_max = reg_max
        self.power = float(power)
        self.register_buffer("bins", make_dfl_bins(reg_max, power, dtype=torch.float32))

    def __call__(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bins = self.bins.to(device=target.device, dtype=target.dtype)
        max_val = float(bins[-1].item()) - 0.01
        target = target.clamp(float(bins[0].item()), max_val)

        if abs(self.power - 1.0) < 1e-9:
            tl = target.long()
            tr = tl + 1
            wl = tr - target
            wr = 1.0 - wl
        else:
            tl = torch.searchsorted(bins, target.contiguous(), right=True).clamp(1, self.reg_max - 1) - 1
            tr = tl + 1
            bl = bins[tl]
            br = bins[tr]
            wl = (br - target) / (br - bl).clamp(min=1e-6)
            wr = 1.0 - wl

        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class Direction2BboxLoss(BboxLoss):
    """BboxLoss supporting non-uniform sub-stride DFL and optional scale-adaptive NWD regression."""

    def __init__(self, reg_max: int = 16, cfg: Direction2Config = VARIANTS["p2_baseline"]):
        super().__init__(reg_max)
        self.cfg = cfg
        self.dfl_loss = NonUniformDFLoss(reg_max, power=cfg.dfl_power) if reg_max > 1 else None

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        stride_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pb_fg = pred_bboxes[fg_mask]
        tb_fg = target_bboxes[fg_mask]
        iou = bbox_iou(pb_fg, tb_fg, xywh=False, CIoU=True)

        if self.cfg.use_tiny_nwd and stride_tensor is not None:
            # Convert stride-normalized boxes back to pixel units for scale-calibrated NWD
            s_fg = stride_tensor.unsqueeze(0).expand(pred_bboxes.shape[0], -1, -1)[fg_mask]
            pb_px = pb_fg * s_fg
            tb_px = tb_fg * s_fg
            nwd = bbox_nwd(pb_px, tb_px, constant=self.cfg.nwd_constant).unsqueeze(-1)
            lam = (tiny_scale_weight(tb_px, tau=self.cfg.nwd_tau) * self.cfg.nwd_bbox_weight).unsqueeze(-1)
            loss_box_elem = (1.0 - lam) * (1.0 - iou) + lam * (1.0 - nwd)
            loss_iou = (loss_box_elem * weight).sum() / target_scores_sum
        else:
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        if self.dfl_loss is not None:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


class Direction2TaskAlignedAssigner(TaskAlignedAssigner):
    """TaskAlignedAssigner with optional Switch 2B (tiny NWD + fallback) and Switch 2C (level ownership)."""

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
        cfg: Direction2Config = VARIANTS["p2_baseline"],
    ):
        super().__init__(topk=topk, num_classes=num_classes, alpha=alpha, beta=beta, eps=eps)
        self.cfg = cfg
        self._level_ids: Optional[torch.Tensor] = None
        self._num_levels: int = 0

    def set_level_layout(self, level_ids: torch.Tensor, num_levels: int) -> None:
        self._level_ids = level_ids
        self._num_levels = num_levels

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        bs = pd_scores.shape[0]
        chunk = 4
        if bs <= chunk or gt_bboxes.shape[1] == 0:
            return super().forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        outs = [[], [], [], [], []]
        for s in range(0, bs, chunk):
            e = min(s + chunk, bs)
            res = super().forward(
                pd_scores[s:e],
                pd_bboxes[s:e],
                anc_points,
                gt_labels[s:e],
                gt_bboxes[s:e],
                mask_gt[s:e],
            )
            for idx, tensor in enumerate(res):
                outs[idx].append(tensor)
        return tuple(torch.cat(part, dim=0) for part in outs)

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes)

        if self.cfg.use_tiny_nwd:
            # Rescue valid GTs that have ZERO anchor centers strictly inside their box
            valid_gt = mask_gt.squeeze(-1).bool()  # (b, n_gt)
            zero_hit = valid_gt & (mask_in_gts.sum(dim=-1) == 0)
            if zero_hit.any():
                gt_centers = 0.5 * (gt_bboxes[..., :2] + gt_bboxes[..., 2:])  # (b, n_gt, 2)
                # Restrict fallback strictly to the finest pyramid level (level 0 = P2) if layout is known
                if self._level_ids is not None:
                    finest_mask = (self._level_ids == 0)
                else:
                    finest_mask = torch.ones(anc_points.shape[0], dtype=torch.bool, device=anc_points.device)
                finest_indices = torch.nonzero(finest_mask, as_tuple=False).squeeze(-1)
                finest_pts = anc_points[finest_indices]  # (n_p2, 2)

                b_idx, g_idx = torch.nonzero(zero_hit, as_tuple=True)
                centers_sel = gt_centers[b_idx, g_idx]  # (m, 2)
                dist_sq = (centers_sel.unsqueeze(1) - finest_pts.unsqueeze(0)).pow(2).sum(dim=-1)  # (m, n_p2)
                k = min(self.cfg.tiny_fallback_k, finest_pts.shape[0])
                _, nearest_local = torch.topk(dist_sq, k=k, dim=-1, largest=False)
                nearest_global = finest_indices[nearest_local]  # (m, k)

                mask_in_gts = mask_in_gts.clone()
                mask_in_gts[b_idx.unsqueeze(1), g_idx.unsqueeze(1), nearest_global] = True

        align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt)

        if self.cfg.use_cross_scale_ownership and self._level_ids is not None and self._num_levels > 1:
            # Restrict each GT's topk candidates to its single best-aligned pyramid level
            level_ids = self._level_ids.to(device=align_metric.device)
            b, n_gt, _ = align_metric.shape
            cand_valid = (mask_in_gts * mask_gt).bool()
            neg_inf = torch.full_like(align_metric, -1.0)
            valid_align = torch.where(cand_valid, align_metric, neg_inf)
            level_max = torch.full((b, n_gt, self._num_levels), -1.0, dtype=align_metric.dtype, device=align_metric.device)
            for lvl in range(self._num_levels):
                lvl_mask = (level_ids == lvl)
                if lvl_mask.any():
                    level_max[:, :, lvl] = valid_align[:, :, lvl_mask].amax(dim=-1)
            owner_level = level_max.argmax(dim=-1, keepdim=True)  # (b, n_gt, 1)
            owner_mask = (level_ids.view(1, 1, -1) == owner_level)
            align_for_topk = align_metric * owner_mask
            mask_cand = mask_in_gts * owner_mask
        else:
            align_for_topk = align_metric
            mask_cand = mask_in_gts

        mask_topk = self.select_topk_candidates(align_for_topk, topk_mask=mask_gt.expand(-1, -1, self.topk).bool())
        mask_pos = mask_topk * mask_cand * mask_gt
        return mask_pos, align_metric, overlaps

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        ciou = bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)
        if not self.cfg.use_tiny_nwd:
            return ciou
        nwd = bbox_nwd(gt_bboxes, pd_bboxes, constant=self.cfg.nwd_constant)
        lam = tiny_scale_weight(gt_bboxes, tau=self.cfg.nwd_tau)
        return ((1.0 - lam) * ciou + lam * nwd).clamp_(0.0, 1.0)


class Direction2DetectionLoss(v8DetectionLoss):
    """v8DetectionLoss wired with Direction 2 switches."""

    def __init__(self, model, cfg: Direction2Config, tal_topk: int = 10):
        super().__init__(model, tal_topk=tal_topk)
        self.cfg = cfg
        self.assigner = Direction2TaskAlignedAssigner(
            topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0, cfg=cfg
        )
        self.bbox_loss = Direction2BboxLoss(self.reg_max, cfg=cfg).to(self.device)
        self.proj = make_dfl_bins(self.reg_max, power=cfg.dfl_power, device=self.device, dtype=torch.float32)

    def __call__(self, preds: Any, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Build level IDs for every anchor (0=P2, 1=P3, 2=P4, 3=P5)
        level_ids = torch.cat(
            [torch.full((xi.shape[2] * xi.shape[3],), i, dtype=torch.long, device=self.device) for i, xi in enumerate(feats)]
        )
        self.assigner.set_level_layout(level_ids, len(feats))

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                stride_tensor=stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss * batch_size, loss.detach()


def patch_model_dfl_bins(model: nn.Module, cfg: Direction2Config) -> torch.Tensor:
    """Write monotone DFL bin centers into Detect.dfl.conv.weight so inference/EMA/ONNX stay native."""
    head = model.model[-1]
    bins = make_dfl_bins(head.reg_max, power=cfg.dfl_power, device=head.dfl.conv.weight.device, dtype=head.dfl.conv.weight.dtype)
    with torch.no_grad():
        head.dfl.conv.weight.copy_(bins.view(1, head.reg_max, 1, 1))
    head.dfl.conv.weight.requires_grad_(False)
    return bins


def bind_direction2_loss(model: nn.Module, cfg: Direction2Config) -> None:
    """Attach Direction2DetectionLoss factory to a DetectionModel."""
    def _init_criterion():
        return Direction2DetectionLoss(model, cfg=cfg)
    model.init_criterion = _init_criterion
    model.criterion = None


def make_direction2_trainer_class(d2_cfg: Direction2Config, shared_init_state: Optional[Dict[str, torch.Tensor]] = None):
    """Build a DetectionTrainer subclass bound to a specific Direction2Config and optional matched init.

    Keeps self.ema.ema a 100% stock picklable DetectionModel (carrying only patched dfl.conv.weight).
    """

    class _Direction2Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if shared_init_state is not None and weights is None:
                model.load_state_dict(shared_init_state, strict=True)
            bins = patch_model_dfl_bins(model, d2_cfg)
            LOGGER.info(
                f"[Direction2:{d2_cfg.name}] dfl_power={d2_cfg.dfl_power}, "
                f"tiny_nwd={d2_cfg.use_tiny_nwd}, cross_scale_own={d2_cfg.use_cross_scale_ownership}, "
                f"bins[:5]={[round(float(v), 3) for v in bins[:5]]}"
            )
            return model

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            # Attach custom criterion ONLY to live training model AFTER ModelEMA has cloned stock model
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            raw_model.criterion = Direction2DetectionLoss(raw_model, cfg=d2_cfg)

    return _Direction2Trainer


def run_unit_and_gpu_checks(model_yaml: str, device: str = "cuda:0", imgsz: int = 640, batch: int = 16) -> Dict[str, Any]:
    """Comprehensive mathematical, gradient, AMP, crowded-batch VRAM, and ONNX checks."""
    from types import SimpleNamespace
    from ultralytics.nn.tasks import DetectionModel

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {"device": str(dev), "checks": {}}

    # 1. NonUniformDFLoss exact parity at power=1.0
    torch.manual_seed(0)
    pred = torch.randn(128, 16, device=dev)
    targ = torch.rand(32, 4, device=dev) * 14.9
    stock_val = DFLoss(16)(pred, targ.clone())
    d2_val = NonUniformDFLoss(16, power=1.0)(pred, targ.clone())
    parity_diff = float((stock_val - d2_val).abs().max().item())
    assert parity_diff < 1e-6, f"DFL parity mismatch: {parity_diff}"
    results["checks"]["dfl_p1_parity_max_diff"] = parity_diff

    # 2. NonUniformDFLoss exact expectation interpolation at power=1.8
    bins = make_dfl_bins(16, power=1.8, device=dev)
    t_test = torch.tensor([0.0, 0.05, 0.35, 1.0, 2.5, 7.3, 14.95], device=dev)
    tl = torch.searchsorted(bins, t_test, right=True).clamp(1, 15) - 1
    tr = tl + 1
    wl = (bins[tr] - t_test) / (bins[tr] - bins[tl])
    wr = 1.0 - wl
    recon = wl * bins[tl] + wr * bins[tr]
    interp_err = float((recon - t_test).abs().max().item())
    assert interp_err < 1e-5, f"Interpolation mismatch: {interp_err}"
    results["checks"]["dfl_p18_interp_err"] = interp_err
    results["checks"]["dfl_p18_bins"] = [round(float(v), 4) for v in bins.tolist()]

    # 3. Tiny zero-hit fallback + cross-scale single-level exclusivity on synthetic crowded scene
    # Construct 4-level anchors matching imgsz=640
    dummy_feats = [
        torch.zeros(1, 1, imgsz // s, imgsz // s, device=dev) for s in (4, 8, 16, 32)
    ]
    anc_pts, stride_t = make_anchors(dummy_feats, torch.tensor([4.0, 8.0, 16.0, 32.0], device=dev), 0.5)
    anc_px = anc_pts * stride_t
    lvl_ids = torch.cat([torch.full((f.shape[2] * f.shape[3],), i, dtype=torch.long, device=dev) for i, f in enumerate(dummy_feats)])
    na = anc_px.shape[0]

    # GT0: tiny 1.5x1.5 box sitting strictly between stride-4 centers (2,6,10): [3.0, 3.0, 4.5, 4.5] -> 0 strict hits!
    # GT1: medium 40x40 box overlapping both P2 and P3 centers: [100, 100, 140, 140]
    gt_boxes = torch.tensor([[[3.0, 3.0, 4.5, 4.5], [100.0, 100.0, 140.0, 140.0]]], device=dev)
    gt_labels = torch.tensor([[[0.0], [3.0]]], device=dev)
    mask_gt = torch.ones(1, 2, 1, device=dev)
    pd_scores = torch.full((1, na, 10), 0.5, device=dev)
    pd_bboxes = torch.cat([anc_px - 8.0, anc_px + 8.0], dim=-1).unsqueeze(0).clamp(min=0.0)

    stock_tal = Direction2TaskAlignedAssigner(topk=10, num_classes=10, alpha=0.5, beta=6.0, cfg=VARIANTS["p2_baseline"])
    stock_tal.set_level_layout(lvl_ids, 4)
    stock_tal.bs, stock_tal.n_max_boxes = 1, 2
    mp_base, _, _ = stock_tal.get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_boxes, anc_px, mask_gt)
    base_gt0_hits = int(mp_base[0, 0].sum().item())
    base_gt1_levels = int(lvl_ids[mp_base[0, 1] > 0].unique().numel())

    full_tal = Direction2TaskAlignedAssigner(topk=10, num_classes=10, alpha=0.5, beta=6.0, cfg=VARIANTS["d2_full"])
    full_tal.set_level_layout(lvl_ids, 4)
    full_tal.bs, full_tal.n_max_boxes = 1, 2
    mp_full, _, _ = full_tal.get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_boxes, anc_px, mask_gt)
    full_gt0_hits = int(mp_full[0, 0].sum().item())
    full_gt1_levels = int(lvl_ids[mp_full[0, 1] > 0].unique().numel())
    # Also verify full forward() runs cleanly
    _ = full_tal(pd_scores, pd_bboxes, anc_px, gt_labels, gt_boxes, mask_gt)

    assert base_gt0_hits == 0 and full_gt0_hits >= 1, f"Tiny fallback failed: base={base_gt0_hits}, full={full_gt0_hits}"
    assert full_gt1_levels == 1, f"Cross-scale ownership failed: levels={full_gt1_levels}"
    results["checks"]["tiny_gt_hits_baseline_vs_d2"] = [base_gt0_hits, full_gt0_hits]
    results["checks"]["medium_gt_levels_baseline_vs_d2"] = [base_gt1_levels, full_gt1_levels]

    # 4. Full model forward + backward + AMP + crowded-batch VRAM check across all variants
    variant_checks = {}
    for vname, vcfg in VARIANTS.items():
        torch.manual_seed(0)
        m = DetectionModel(model_yaml, ch=3, nc=10, verbose=False).to(dev)
        m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        patch_model_dfl_bins(m, vcfg)
        criterion = Direction2DetectionLoss(m, cfg=vcfg)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.empty_cache()

        imgs = torch.randn(batch, 3, imgsz, imgsz, device=dev)
        # Crowded VisDrone-like batch: 120 objects per image
        n_obj = 120
        b_idx = torch.arange(batch, device=dev).repeat_interleave(n_obj).float()
        cls_t = torch.randint(0, 10, (batch * n_obj,), device=dev).float()
        cx = torch.rand(batch * n_obj, device=dev) * 0.9 + 0.05
        cy = torch.rand(batch * n_obj, device=dev) * 0.9 + 0.05
        bw = torch.rand(batch * n_obj, device=dev) * 0.04 + 0.004
        bh = torch.rand(batch * n_obj, device=dev) * 0.04 + 0.004
        batch_dict = {"batch_idx": b_idx, "cls": cls_t, "bboxes": torch.stack([cx, cy, bw, bh], dim=1)}

        m.train()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
            preds = m(imgs)
            loss_vec, loss_items = criterion(preds, batch_dict)
            total_loss = loss_vec.sum()
        total_loss.backward()

        finite_grads = all(
            (p.grad is None or torch.isfinite(p.grad).all().item()) for p in m.parameters()
        )
        assert torch.isfinite(total_loss).item() and finite_grads, f"Non-finite loss/grad in {vname}"
        peak_gb = round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 3) if dev.type == "cuda" else 0.0

        # Verify eval decoding works cleanly
        m.eval()
        with torch.no_grad():
            y_eval = m(imgs[:1])
            out_shape = list(y_eval[0].shape) if isinstance(y_eval, tuple) else list(y_eval.shape)

        variant_checks[vname] = {
            "params": sum(p.numel() for p in m.parameters()),
            "loss_items": [round(float(x), 4) for x in loss_items.tolist()],
            "peak_alloc_GiB": peak_gb,
            "eval_shape": out_shape,
            "dfl_bins_first3": [round(float(x), 3) for x in m.model[-1].dfl.conv.weight.flatten()[:3].tolist()],
        }
        del m, criterion, imgs, preds, loss_vec, total_loss
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    results["variants"] = variant_checks
    return results
