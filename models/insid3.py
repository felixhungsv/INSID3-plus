"""INSID3: In-context segmentation with a frozen DINOv3 encoder.

Extensions (CVPDL final project), all off by default so the original method is
reproduced exactly unless enabled:
  * cluster_method='scipy'  exact same clustering via scipy NN-chain (speed, same partition)
  * cluster_method='pooled' cluster a 2x2-pooled grid + full-res re-assignment (speed)
  * cluster_method='grid'   spatially-constrained clustering (tried, rejected: slower & worse)
  * fast_ops=True           vectorized per-cluster statistics (speed, same output)
  * kshot_proto='max'       multi-prototype k-shot fusion (max over shots)
  * kshot_backward='pooled' backward matching against the pooled reference set
  * tta_flip=True          horizontal-flip test-time augmentation of features
  * feat_layers=[...]       average L2-normalized features of several blocks
  * self_support=b          SSP-style target self-prototype refinement
  * bg_reject=m             reject clusters closer to reference-background prototypes
  * tau_ensemble=[...]      multi-granularity clustering ensemble (one dendrogram)
  * adaptive_rho=r          adaptive granularity: finer dendrogram cut when the
                            seed cluster is mostly not a candidate (small objects)
  * bw_csls_k=k             [round 19] hubness-corrected (CSLS) backward matching
  * bw_knn=k, bw_temp=t     [round 19] k-NN label-fusion vote in backward matching
  * cmn_alpha=a             [round 22] per-image feature mean normalisation (speech CMN)
  * back_score=True         [video] last_back = soft IoU of the prediction projected back onto
                            the reference masks (quality score, used with tau_select)
  * split_sep=s, split_dsim=d [round 25] split test on the final mask (statistics: X-means)
                            before cross-image matching
  * self.last_timing        per-stage wall-clock timings (ms) of the last call
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import math
from PIL import Image

from utils.clustering import (agglomerative_clustering, grid_agglomerative_clustering,
                              scipy_agglomerative_clustering, pooled_agglomerative_clustering,
                              scipy_multi_cut,
                              compute_cluster_prototypes, compute_cluster_prototypes_fast,
                              cluster_mean)
from utils.data import build_transform, downsample_mask, load_image, load_mask
from utils.keypoints import kernel_softargmax_get_matches_logits, rescale_points
from utils.refinement import upsample_mask, init_crf, crf_refine, pamr_refine


class _Timer:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.t = {}
        self._last = None

    def start(self):
        if self.enabled:
            torch.cuda.synchronize()
            self._last = time.perf_counter()

    def lap(self, name: str):
        if self.enabled:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.t[name] = self.t.get(name, 0.0) + 1000 * (now - self._last)
            self._last = now


class INSID3(nn.Module):
    """Training-free in-context segmentation using a frozen DINOv3 encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        image_size: int = 1024,
        svd_components: int = 500,
        tau: float = 0.6,
        merge_threshold: float = 0.2,
        mask_refiner: str = "bilinear",
        crf_size: int = 640,
        resize_to_orig_size: bool = True,
        device: str = "cuda",
        cluster_method: str = "dense",
        fast_ops: bool = False,
        kshot_proto: str = "mean",
        kshot_backward: str = "vote",
        profile: bool = False,
        tta_flip: bool = False,
        feat_layers: list | None = None,
        self_support: float = 0.0,
        self_support_iters: int = 1,
        bg_reject: float = -1.0,
        bg_protos: int = 8,
        tau_ensemble: list | None = None,
        tau_select: list | None = None,
        tau_stab_q: float = 0.95,
        fisher_alpha: float = 0.0,
        intra_prop_w: float = 0.0,
        intra_prop_k: int = 20,
        intra_prop_temp: float = 0.1,
        ss_erode: int = 0,
        adaptive_rho: float = 0.0,
        adaptive_tau: float = 0.75,
        seed_mode: str = "proto",
        ss_weighted: bool = False,
        ss_min_patches: int = 0,
        ss_max_growth: float = 0.0,
        ss_intra: bool = False,
        ss_ref_min: float | None = None,
        ss_area0: float = 0.0,
        ss_max_ref_drop: float | None = None,
        bw_knn: int = 1,
        bw_temp: float = 0.1,
        bw_csls_k: int = 0,
        cmn_alpha: float = 0.0,
        split_sep: float | None = None,
        split_dsim: float = 0.15,
        basis_eval: bool = False,
        local_matching: bool = False,
        cycle_semantic: bool = False,
        back_score: bool = False,
    ):
        super().__init__()
        self.cycle_semantic = cycle_semantic
        if cycle_semantic:
            if local_matching or tau_select or adaptive_rho > 0:
                raise ValueError("Cycle-semantic requires MG. Disable local-only and adaptive tau modes.")
            cuts = [0.5, 0.6, 0.7, 0.8]
            if tau_ensemble and list(tau_ensemble) != cuts:
                raise ValueError("Cycle-semantic uses tau cuts 0.5, 0.6, 0.7, 0.8.")
            if self_support not in (0.0, 0.5) or ss_max_ref_drop not in (None, 0.1) or self_support_iters != 1:
                raise ValueError("Cycle-semantic uses one SS step (0.5) and a leak gate (0.1).")
            tau_ensemble, self_support, ss_max_ref_drop = cuts, 0.5, 0.1
        self.local_matching = local_matching
        self.back_score = back_score   # [Ours, video] also store last_back (see tau_select branch)
        self.encoder = encoder
        self.device = device
        self.image_size = image_size
        self.svd_components = svd_components
        self.tau = tau
        self.merge_threshold = merge_threshold
        self.mask_refiner = mask_refiner
        self.crf_size = crf_size
        self.resize_to_orig_size = resize_to_orig_size
        self.cluster_method = cluster_method
        self.fast_ops = fast_ops
        self.kshot_proto = kshot_proto
        self.kshot_backward = kshot_backward
        self.profile = profile
        self.tta_flip = tta_flip
        self.feat_layers = list(feat_layers) if feat_layers else None
        self.self_support = self_support
        self.self_support_iters = self_support_iters
        self.bg_reject = bg_reject   # margin; < 0 disables
        self.n_bg_protos = bg_protos
        self._bg_protos = None
        self.tau_ensemble = list(tau_ensemble) if tau_ensemble else None
        self.tau_select = sorted(tau_select) if tau_select else None
        self.tau_stab_q = tau_stab_q
        self.fisher_alpha = fisher_alpha
        self.intra_prop_w = intra_prop_w
        self.intra_prop_k = intra_prop_k
        self.intra_prop_temp = intra_prop_temp
        self._prop_feat = None
        self.ss_erode = ss_erode
        self.adaptive_rho = adaptive_rho
        self.adaptive_tau = adaptive_tau
        self.seed_mode = seed_mode
        self.ss_weighted = ss_weighted
        self.ss_min_patches = ss_min_patches
        self.ss_max_growth = ss_max_growth
        self.ss_intra = ss_intra
        self.ss_ref_min = ss_ref_min
        self.ss_area0 = ss_area0
        self.ss_max_ref_drop = ss_max_ref_drop
        self.bw_knn = bw_knn
        self.bw_temp = bw_temp
        self.bw_csls_k = bw_csls_k
        self.cmn_alpha = cmn_alpha
        self.split_sep = split_sep
        self.split_dsim = split_dsim
        self._split_ctx = None
        self._intra_override = None
        self.last_timing = {}

        # The official code builds the positional basis while the encoder is still in train mode.
        # DINOv3's RoPE then applies its random coordinate augmentation (shift/jitter/rescale,
        # dinov3/layers/rope_position_encoding.py), so the basis depends on the random seed.
        # basis_eval=True builds it in eval mode (deterministic). Default False = official behaviour.
        self.basis_eval = basis_eval
        if basis_eval:
            was_training = self.encoder.training
            self.encoder.eval()
        self.positional_basis = self._build_positional_basis(self.device)
        if basis_eval:
            self.encoder.train(was_training)

        if mask_refiner == 'crf':
            self._crf_size = (self.crf_size, self.crf_size)
            self._crf, self._crf_band_px, self._crf_p_core = init_crf(
                self.crf_size, self.device
            )

        self._transform = build_transform(image_size)
        self.reset_state()

    def reset_state(self) -> None:
        """Clear cached reference/target inputs and their original sizes."""
        self._ref_images = None
        self._ref_masks = None
        self._tgt_image = None
        self._orig_tgt_size = None
        self._orig_ref_size = None

    # ──────── State setup ────────

    def set_reference(self, image: str | Image.Image | torch.Tensor,
                      mask: str | Image.Image | torch.Tensor | None = None) -> None:
        """Set reference image and optional mask from file paths, PIL Images, or tensors.

        Args:
            image: path (str), PIL Image, or tensor (*,C,H,W) normalized as the model expects.
            mask: path (str), PIL Image, tensor (*, H, W), or None for matching-only use.
        """
        img_tensor, self._orig_ref_size = load_image(image, self._transform, self.device)

        mask_tensor = None
        if mask is not None:
            mask_tensor = load_mask(mask, self.image_size, self.device)

        if self._ref_images is None:
            self._ref_images = img_tensor
            self._ref_masks = mask_tensor
        else:
            self._ref_images = torch.cat([self._ref_images, img_tensor], dim=0)
            self._ref_masks = torch.cat([self._ref_masks, mask_tensor], dim=0)

    def set_target(self, image: str | Image.Image | torch.Tensor) -> None:
        """Set target image from a file path, PIL Image, or tensor."""
        img_tensor, self._orig_tgt_size = load_image(image, self._transform, self.device)
        self._tgt_image = img_tensor

    # ──────── Public API ────────

    def segment(self) -> torch.Tensor:
        """Run prediction using previously set reference(s) and target.

        Returns:
            pred_mask: (H, W) boolean mask.
        """
        if self._ref_images is None or self._ref_masks is None or self._tgt_image is None:
            raise RuntimeError('segment() requires reference image(s), reference mask(s), and a target image.')
        pred = self.predict_mask(self._ref_images, self._ref_masks, self._tgt_image)
        if self.split_sep is not None and self._split_ctx is not None:
            pred = self._split_test(pred)

        self.reset_state()
        return pred

    def match(self, src_kps: torch.Tensor, use_debiased: bool = True) -> torch.Tensor:
        """Match source keypoints using previously set reference and target.

        Returns:
            pred_kps: (N, 2) predicted keypoint coordinates in the target image.
        """
        if self._ref_images is None or self._tgt_image is None:
            raise RuntimeError('match() requires a reference image and a target image.')
        pred = self.predict_keypoint(self._ref_images, src_kps, self._tgt_image, use_debiased=use_debiased)

        self.reset_state()
        return pred

    # ──────── Inference: segmentation ────────

    @torch.no_grad()
    def predict_mask(self, ref_images: torch.Tensor, ref_masks: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        """Segment the target image given reference image(s) and mask(s).

        Args:
            ref_images: (S, C, H, W) reference image(s).
            ref_masks:  (S, H, W) binary reference mask(s).
            tgt_image:  (1, C, H, W) target image.

        Returns:
            pred_mask: (H, W) boolean mask.
        """
        timer = _Timer(self.profile)
        timer.start()
        S = ref_images.shape[0]
        imgs = torch.cat([ref_images, tgt_image], dim=0).unsqueeze(0)

        # Feature extraction
        fmaps = self._extract_features(imgs)
        fmaps_norm = F.normalize(fmaps, p=2, dim=2)
        _, _, C, h, w = fmaps_norm.shape

        ref_masks = ref_masks.unsqueeze(1)
        feat_tgt = fmaps_norm[:, S]
        self._prop_feat = feat_tgt[0] if self.intra_prop_w > 0 else None

        # Positional debiasing
        fmaps_debiased = self._debias_features(fmaps_norm)
        if self.cmn_alpha > 0:
            # [Ours, round 22] Cepstral mean normalisation, borrowed from speech recognition:
            # there a fixed channel (microphone, room) adds the same offset to every frame of
            # an utterance and is removed by subtracting the utterance mean. Here the analogue
            # is an image-level component shared by all patches of one image (lighting,
            # colour cast, scene type). Removing each image's mean patch feature before the
            # cross-image steps makes reference-target similarity depend less on how alike
            # the two images are overall and more on the object.
            mu = fmaps_debiased.mean(dim=(3, 4), keepdim=True)
            fmaps_debiased = F.normalize(fmaps_debiased - self.cmn_alpha * mu, p=2, dim=2)
        if self.fisher_alpha > 0:
            # [Ours] Reference-discriminative channel weighting: weight each feature
            # channel by how well it separates the reference object from the
            # reference's OWN background (Fisher ratio), then renormalise. Cross-image
            # matching (candidates, seed, cluster scores, self-support, gate) then
            # emphasises what makes this object distinct, not what it shares with
            # its surroundings.
            fg_l, bg_l = [], []
            for s_ in range(S):
                m_ = downsample_mask(ref_masks[s_:s_+1], h, w)          # ref_masks: (S, 1, H, W)
                X = fmaps_debiased[0, s_].reshape(fmaps_debiased.shape[2], -1)
                fg_l.append(X[:, m_.reshape(-1)]); bg_l.append(X[:, ~m_.reshape(-1)])
            fg, bg = torch.cat(fg_l, 1).float(), torch.cat(bg_l, 1).float()
            if fg.shape[1] > 1 and bg.shape[1] > 1:
                fis = (fg.mean(1) - bg.mean(1)) ** 2 / (fg.var(1) + bg.var(1) + 1e-6)
                wgt = (fis / fis.mean()).clamp(min=1e-6) ** (self.fisher_alpha / 2)
                fmaps_debiased = F.normalize(fmaps_debiased * wgt.view(1, 1, -1, 1, 1).to(fmaps_debiased.dtype), p=2, dim=2)
        feat_refs_deb = fmaps_debiased[:, :S]
        feat_tgt_deb = fmaps_debiased[:, S]
        self._split_ctx = (feat_refs_deb[0].float(), ref_masks, feat_tgt_deb[0].float()) if self.split_sep is not None else None
        timer.lap('encoder+debias')

        # Reference prototype(s): (C, P). Original: P=1 (mean over shots).
        ref_prototypes = []
        for s in range(S):
            mask_s = downsample_mask(ref_masks[s:s+1], h, w)
            fg = feat_refs_deb[0, s, :, mask_s]
            if fg.shape[1] > 0:
                ref_prototypes.append(fg.mean(dim=1))
        # [Ours] Reference background prototypes (negatives), k-means in the
        # debiased space; used to reject target clusters that look like the
        # reference background more than like the reference object.
        self._bg_protos = None
        if self.bg_reject >= 0:
            bgs = []
            for s_ in range(S):
                mask_s = downsample_mask(ref_masks[s_:s_+1], h, w)
                bgs.append(feat_refs_deb[0, s_, :, ~mask_s].T.float())
            bg = torch.cat(bgs, 0)
            if bg.shape[0] >= self.n_bg_protos:
                g = torch.Generator(device=bg.device).manual_seed(0)
                cent = bg[torch.randperm(bg.shape[0], generator=g, device=bg.device)[:self.n_bg_protos]]
                for _ in range(10):
                    assign = (bg @ cent.T).argmax(1)
                    cent = F.normalize(torch.zeros_like(cent).index_add_(0, assign, bg), dim=1)
                self._bg_protos = cent  # (Kb, C)

        if self.kshot_proto == 'max':
            ref_prototype = F.normalize(torch.stack(ref_prototypes, dim=1), p=2, dim=0)
        else:
            ref_prototype = F.normalize(
                torch.stack(ref_prototypes).mean(dim=0), p=2, dim=0
            ).unsqueeze(1)

        # Candidate localization (forward + backward matching)
        candidate_mask = self._locate_candidates(
            feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w
        )
        timer.lap('matching')
        if candidate_mask.sum() == 0:
            out = self._finalize_mask(candidate_mask, tgt_image)
            self.last_timing = timer.t
            return out

        if self.local_matching:
            if S != 1:
                raise ValueError("Local matching expects exactly one reference.")
            from .local_matching import local_mask
            foreground = downsample_mask(ref_masks[:1], h, w).reshape(h, w)
            local = local_mask(feat_refs_deb[0, 0], feat_tgt_deb[0], foreground)
            if local is not None:
                timer.lap('local_matching')
                out = self._finalize_mask(local, tgt_image)
                self.last_timing = timer.t
                return out

        # Fine-grained clustering
        feat_tgt_flat = feat_tgt[0].reshape(C, -1).permute(1, 0)
        if self.adaptive_rho > 0:
            # [Ours] Adaptive granularity: one dendrogram, two cuts. If the seed
            # cluster at tau is mostly NOT covered by candidate patches (object
            # much smaller than its cluster), aggregate on the finer cut instead.
            feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
            coarse, fine = scipy_multi_cut(feat_tgt_flat, [self.tau, self.adaptive_tau])
            labels = coarse
            K0 = int(coarse.max().item()) + 1
            cp0 = compute_cluster_prototypes_fast(feat_tgt_deb_flat, coarse, K0)
            cl0 = coarse.reshape(h, w)
            matched = candidate_mask & (cl0 >= 0)
            if matched.sum() > 0:
                ids = cl0[matched].unique()
                seed = ids[int(self._proto_sim(cp0[ids].T, ref_prototype).argmax())]
                in_seed = cl0 == seed
                frac = (in_seed & candidate_mask).sum().float() / in_seed.sum().float()
                if frac < self.adaptive_rho:
                    labels = fine
            self.last_adaptive = labels is fine
            cluster_labels = labels.reshape(h, w)
            K = int(cluster_labels.max().item()) + 1
            cluster_protos = compute_cluster_prototypes_fast(feat_tgt_deb_flat, labels, K)
            timer.lap('clustering')
            pred_mask = self._aggregate_with_support(
                candidate_mask, cluster_labels, cluster_protos, K,
                ref_prototype, feat_tgt, feat_tgt_deb, h, w)
            timer.lap('seed+aggregate')
            out = self._finalize_mask(pred_mask, tgt_image)
            timer.lap('finalize')
            self.last_timing = timer.t
            return out
        if self.tau_select:
            # [Ours] Stability-selected granularity: one dendrogram cut at several
            # thresholds; the full pipeline (seed + aggregation + self-support/gate)
            # runs on every cut, and we keep the COARSEST cut whose prediction is
            # stable, i.e. agrees (mean IoU >= q) with the predictions of its
            # neighbouring cuts. Falls back to the default tau if none is stable.
            feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
            taus = self.tau_select
            preds = []
            for labels in scipy_multi_cut(feat_tgt_flat, taus):
                cl = labels.reshape(h, w)
                Kc = int(cl.max().item()) + 1
                cp = compute_cluster_prototypes_fast(feat_tgt_deb_flat, labels, Kc)
                preds.append(self._aggregate_with_support(
                    candidate_mask, cl, cp, Kc, ref_prototype, feat_tgt, feat_tgt_deb, h, w))

            def _iou(a, b):
                u = (a | b).sum().item()
                return 1.0 if u == 0 else (a & b).sum().item() / u
            stab = [sum(_iou(preds[i], preds[j]) for j in (i - 1, i + 1) if 0 <= j < len(taus))
                    / sum(1 for j in (i - 1, i + 1) if 0 <= j < len(taus)) for i in range(len(taus))]
            ok = [i for i in range(len(taus)) if stab[i] >= self.tau_stab_q]
            pick = max(ok) if ok else min(range(len(taus)), key=lambda i: abs(taus[i] - self.tau))
            self.last_tau = taus[pick]
            self.last_stab = sum(stab) / len(stab)   # [Ours] stability as a quality score of this prediction
            if self.back_score:
                # [Ours, video] second quality score: project the predicted mask back onto the references
                # (attention, as in cycle-semantic) and measure the soft IoU with their KNOWN masks. Stability
                # only says that the cuts agree with each other, not that they agree with the references.
                from .local_matching import back_projection_iou
                foreground = torch.stack([downsample_mask(ref_masks[s:s+1], h, w).reshape(h, w) for s in range(S)])
                query = F.normalize(feat_tgt_deb[0].float().flatten(1).T, dim=1)
                refs = F.normalize(feat_refs_deb[0].float(), dim=1)
                self.last_back = float(back_projection_iou(refs, query, foreground, preds[pick][None]).mean())
            timer.lap('clustering')
            out = self._finalize_mask(preds[pick], tgt_image)
            timer.lap('finalize')
            self.last_timing = timer.t
            return out
        if self.tau_ensemble:
            # [Ours] multi-granularity ensemble: one dendrogram, several cuts,
            # per-cut aggregation, pixel-wise majority vote.
            feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
            votes = torch.zeros(h, w, device=feat_tgt.device)
            # Match the evaluation branch's per-cluster means for the new preset; with fast_ops the same
            # means are computed in one scatter (checked pixel-identical, about 100x faster here).
            prototypes = compute_cluster_prototypes if self.cycle_semantic and not self.fast_ops else compute_cluster_prototypes_fast
            for labels in scipy_multi_cut(feat_tgt_flat, self.tau_ensemble):
                cl = labels.reshape(h, w)
                Kc = int(cl.max().item()) + 1
                cp = prototypes(feat_tgt_deb_flat, labels, Kc)
                votes += self._aggregate_with_support(
                    candidate_mask, cl, cp, Kc, ref_prototype, feat_tgt, feat_tgt_deb, h, w).float()
            pred_mask = votes > len(self.tau_ensemble) / 2
            timer.lap('clustering')
            if self.cycle_semantic:
                from .local_matching import cycle_semantic_mask

                foreground = torch.stack([downsample_mask(ref_masks[s:s+1], h, w).reshape(h, w) for s in range(S)])
                pred_mask = cycle_semantic_mask(
                    feat_refs_deb[0], feat_tgt_deb[0], foreground, pred_mask
                )
                timer.lap('cycle_semantic')
            out = self._finalize_mask(pred_mask, tgt_image)
            timer.lap('finalize')
            self.last_timing = timer.t
            return out
        if self.cluster_method == 'grid':
            cluster_labels = grid_agglomerative_clustering(feat_tgt_flat, self.tau, h, w).reshape(h, w)
        elif self.cluster_method == 'scipy':
            cluster_labels = scipy_agglomerative_clustering(feat_tgt_flat, self.tau).reshape(h, w)
        elif self.cluster_method == 'pooled':
            cluster_labels = pooled_agglomerative_clustering(feat_tgt_flat, self.tau, h, w).reshape(h, w)
        else:
            cluster_labels = agglomerative_clustering(feat_tgt_flat, self.tau).reshape(h, w)
        K = int(cluster_labels.max().item()) + 1
        timer.lap('clustering')

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        protos_fn = compute_cluster_prototypes_fast if self.fast_ops else compute_cluster_prototypes
        cluster_protos = protos_fn(feat_tgt_deb_flat, cluster_labels.view(-1), K)

        # Seed selection and cluster aggregation
        pred_mask = self._aggregate_with_support(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w
        )
        timer.lap('seed+aggregate')

        out = self._finalize_mask(pred_mask, tgt_image)
        timer.lap('finalize')
        self.last_timing = timer.t
        return out

    def _aggregate_with_support(self, candidate_mask, cluster_labels, cluster_protos, K,
                                ref_prototype, feat_tgt, feat_tgt_deb, h, w):
        """Seed selection + aggregation, followed by optional self-support rounds."""
        pred_mask = self._seed_and_aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w
        )

        # [Ours] Self-support refinement (cf. SSP, Fan et al. ECCV'22): mix the
        # reference prototype with a prototype of the target's own predicted
        # foreground and aggregate again (no extra encoder pass).
        for _ in range(self.self_support_iters if self.self_support > 0 else 0):
            if pred_mask.sum() == 0 or pred_mask.sum() < self.ss_min_patches:
                # [Ours] gate: too little support -> unreliable self-prototype
                break
            support = pred_mask
            if self.ss_erode > 0:
                # [Ours] use only the confident interior of the first prediction
                r = self.ss_erode
                er = -F.max_pool2d(-pred_mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5
                if er.sum() > 0:
                    support = er
            fs = feat_tgt_deb[0][:, support]                       # (C, n)
            if self.ss_weighted:
                # [Ours] weight support patches by their similarity to the reference
                wgt = self._proto_sim(fs, ref_prototype).clamp(min=0) + 1e-6
                tgt_proto = F.normalize((fs * wgt).sum(dim=1), dim=0)[:, None]
            else:
                tgt_proto = F.normalize(fs.mean(dim=1), dim=0)[:, None]
            beta = self.self_support
            if self.ss_area0 > 0:
                # [Ours] size-adaptive beta: trust the self-prototype less when the
                # first prediction is small (small support = unreliable prototype)
                beta = beta * min(1.0, float(pred_mask.float().mean()) / self.ss_area0)
            mixed = F.normalize((1 - beta) * ref_prototype + beta * tgt_proto, dim=0)
            if self.ss_intra:
                self._intra_override = F.normalize(feat_tgt[0][:, support].float().mean(dim=1), dim=0)
            # The evaluated MG variant includes the first prediction in its SS candidate set.
            ss_candidates = candidate_mask | pred_mask if self.cycle_semantic else candidate_mask
            new_mask = self._seed_and_aggregate(
                ss_candidates, cluster_labels, cluster_protos, K,
                mixed, feat_tgt, feat_tgt_deb, h, w
            )
            self._intra_override = None
            if self.ss_max_growth > 0 and new_mask.sum() > self.ss_max_growth * pred_mask.sum():
                # [Ours] leak guard: self-support exploded the mask -> keep the
                # first prediction (typical leak onto a large look-alike region)
                break
            if self.ss_max_ref_drop is not None:
                # [Ours] Relative reference-consistency gate: if the region that
                # self-support ADDS is much less similar to the reference than the
                # already-found core, it is a leak onto a look-alike neighbour
                # (ball -> glove, small car -> roof): keep the first prediction.
                add = new_mask & ~pred_mask
                if add.any():
                    C_ = feat_tgt_deb.shape[1]
                    rs = self._proto_sim(feat_tgt_deb[0].reshape(C_, -1), ref_prototype).reshape(h, w)
                    if float(rs[pred_mask].mean() - rs[add].mean()) > self.ss_max_ref_drop:
                        break
            if getattr(self, 'collect_ss_info', False):
                # [Analysis] per-episode signals available at inference time
                C_ = feat_tgt_deb.shape[1]
                deb = feat_tgt_deb[0].reshape(C_, -1)
                rs = self._proto_sim(deb, ref_prototype).reshape(h, w)
                core, add = pred_mask, new_mask & ~pred_mask
                fo = F.normalize(feat_tgt[0].reshape(feat_tgt.shape[1], -1).float(), dim=0).reshape(-1, h, w)
                core_o = F.normalize(fo[:, core].mean(1), dim=0)
                self.last_ss_info = dict(
                    a1=float(core.float().mean()), a2=float(new_mask.float().mean()),
                    growth=float(new_mask.sum()) / max(float(core.sum()), 1.0),
                    n_add=int(add.sum()), n_removed=int((pred_mask & ~new_mask).sum()),
                    cos_pt_pr=float((tgt_proto[:, 0] * ref_prototype.mean(1)).sum()),
                    ref_core=float(rs[core].mean()),
                    ref_add=float(rs[add].mean()) if add.any() else float('nan'),
                    intra_add=float((core_o[:, None] * fo[:, add]).sum(0).mean()) if add.any() else float('nan'),
                    cand_add=float(candidate_mask[add].float().mean()) if add.any() else float('nan'),
                )
            if self.ss_ref_min is not None:
                # [Ours] reference-consistency: a cluster may only be ADDED by the
                # self-support round if it still resembles the reference itself
                C_ = feat_tgt_deb.shape[1]
                ref_sim = self._proto_sim(feat_tgt_deb[0].reshape(C_, -1), ref_prototype)
                cl_ref = cluster_mean(ref_sim, cluster_labels.reshape(-1), K)
                ok = (cl_ref > self.ss_ref_min)[cluster_labels.clamp(min=0)] & (cluster_labels >= 0)
                new_mask = (new_mask & ok) | (new_mask & pred_mask)
            pred_mask = new_mask
        return pred_mask

    @torch.no_grad()
    def _split_test(self, p: torch.Tensor) -> torch.Tensor:
        """[Ours, round 25] Split test on the final mask, borrowed from statistics (X-means /
        G-means decide whether one cluster should be two). Over-segmentation merges the target
        with an adjacent, related object (knife + fork); a target-side prototype separates the two
        much better than the reference prototype. 2-means inside the predicted patches (seeded by
        the patches most / least similar to the reference prototype); keep only the half closer to
        the reference if the halves are far apart (cos of centroids < split_sep) AND that half is
        clearly more reference-like (difference in reference similarity > split_dsim)."""
        fr, rmk, ft = self._split_ctx
        S, C, h, w = fr.shape
        pr = (F.interpolate(p[None, None].float(), size=(h, w), mode='area')[0, 0] > 0.5).reshape(-1)
        rm = (F.interpolate(rmk.reshape(S, 1, *rmk.shape[-2:]).float(), size=(h, w), mode='area')[:, 0] > 0.5)
        fg = fr.permute(1, 0, 2, 3)[:, rm]                      # (C, n) reference object patches
        if fg.shape[1] < 2 or pr.sum() < 4:
            return p
        rp = F.normalize(fg.mean(1), dim=0)
        ft = ft.reshape(C, -1)
        pf = ft[:, pr]
        s = rp @ pf
        cA, cB = pf[:, s.argmax()], pf[:, s.argmin()]
        for _ in range(10):
            a_ = (cA @ pf) >= (cB @ pf)
            if a_.all() or (~a_).all():
                break
            cA, cB = F.normalize(pf[:, a_].mean(1), dim=0), F.normalize(pf[:, ~a_].mean(1), dim=0)
        self.last_split = (float(cA @ cB), float(rp @ cA - rp @ cB))
        if not (self.last_split[0] < self.split_sep and self.last_split[1] > self.split_dsim):
            return p
        A = ((cA @ ft) >= (cB @ ft)).reshape(1, 1, h, w).float()
        return p & (F.interpolate(A, size=p.shape, mode='nearest')[0, 0] > 0.5)

    # ──────── Inference: semantic correspondence ────────

    @torch.no_grad()
    def predict_keypoint(self, ref_image: torch.Tensor, ref_kps: torch.Tensor, tgt_image: torch.Tensor, use_debiased: bool = False) -> torch.Tensor:
        """Predict target keypoints given a reference image and keypoints.

        Args:
            ref_image: (1, C, H, W) reference image.
            ref_kps: (K, 2) reference keypoints in original reference-image pixels.
            tgt_image: (1, C, H, W) target image.
            use_debiased: Whether to use debiased features for matching.

        Returns:
            pred_keypoints: (K, 2) predicted target keypoints in original target-image pixels.
        """

        if not isinstance(ref_kps, torch.Tensor):
            ref_kps = torch.tensor(ref_kps, dtype=torch.float32, device=tgt_image.device)
        else:
            ref_kps = ref_kps.to(tgt_image.device).float()

        imgs = torch.cat([ref_image, tgt_image], dim=0).unsqueeze(0)
        fmaps_norm = F.normalize(self._extract_features(imgs), p=2, dim=2)
        if use_debiased:
            fmaps_norm = self._debias_features(fmaps_norm)

        feat_ref = fmaps_norm[0, 0]
        feat_tgt = fmaps_norm[0, 1]
        _, h, w = feat_ref.shape

        src_kps_feat = rescale_points(ref_kps, self._orig_ref_size, (h, w))
        src_xy = src_kps_feat.round().long()
        src_x = src_xy[..., 0].clamp_(0, w - 1)
        src_y = src_xy[..., 1].clamp_(0, h - 1)
        src_desc = feat_ref[:, src_y, src_x].transpose(0, 1)
        sim_map = (src_desc @ feat_tgt.flatten(1)).view(1, -1, h, w)
        matches = kernel_softargmax_get_matches_logits(sim_map, 0.04, 7)
        return rescale_points(matches, (h, w), self._orig_tgt_size)[0]

    # ──────── Feature extraction ────────

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """(N,3,H,W) -> (N,C,h,w). Original: last layer only. With
        feat_layers (ours): mean of the L2-normalized outputs of those blocks."""
        if self.feat_layers is None:
            return self.encoder.get_intermediate_layers(x, n=1, reshape=True)[0]
        outs = self.encoder.get_intermediate_layers(x, n=self.feat_layers, reshape=True)
        return torch.stack([F.normalize(o.float(), dim=1) for o in outs]).mean(0)

    @torch.no_grad()
    def _extract_features(self, imgs: torch.Tensor) -> torch.Tensor:
        B, T = imgs.shape[:2]
        x = einops.rearrange(imgs, 'b t c h w -> (b t) c h w')
        if self.tta_flip:
            # [Ours] horizontal-flip TTA: encode x and flip(x) in one batch,
            # flip the second half back and average the (normalized) features.
            x = torch.cat([x, torch.flip(x, dims=[-1])], dim=0)
        if x.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                fmaps = self._encode(x)
        else:
            fmaps = self._encode(x)
        if self.tta_flip:
            n = fmaps.shape[0] // 2
            fmaps = 0.5 * (F.normalize(fmaps[:n].float(), dim=1)
                           + torch.flip(F.normalize(fmaps[n:].float(), dim=1), dims=[-1]))
        return einops.rearrange(fmaps, '(b t) c h w -> b t c h w', b=B)

    # ──────── Positional debiasing ────────

    @torch.no_grad()
    def _build_positional_basis(self, device: str) -> torch.Tensor:
        """Estimate the positional subspace from a noise image via SVD."""
        from torchvision.transforms.functional import normalize
        noise_img = normalize(
            torch.zeros(1, 3, self.image_size, self.image_size),
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        ).to(device)
        self.encoder.to(device)
        noise_fmaps = self._encode(noise_img)
        noise_fmaps = F.normalize(noise_fmaps, p=2, dim=1)

        E = einops.rearrange(noise_fmaps, 'b c h w -> c (b h w)')
        E = E - E.mean(dim=1, keepdim=True)
        U, _, _ = torch.linalg.svd(E, full_matrices=False)
        return U[:, :self.svd_components].contiguous()

    def _debias_features(self, fmaps_norm: torch.Tensor) -> torch.Tensor:
        """Project features onto the orthogonal complement of the positional subspace."""
        B, T, C, H, W = fmaps_norm.shape
        X = fmaps_norm.reshape(B * T, C, H * W)

        basis = self.positional_basis.to(device=X.device, dtype=X.dtype)
        P_perp = torch.eye(C, device=X.device, dtype=X.dtype) - basis @ basis.T
        X_deb = torch.matmul(P_perp.unsqueeze(0), X).reshape(B, T, C, H, W)
        return F.normalize(X_deb, p=2, dim=2)

    # ──────── Prototype similarity ────────

    @staticmethod
    def _proto_sim(feats: torch.Tensor, ref_prototype: torch.Tensor) -> torch.Tensor:
        """Similarity of (C, N) features to the (C, P) prototypes, max over P."""
        return (ref_prototype.T @ feats).max(dim=0).values

    # ──────── Candidate localization ────────

    def _locate_candidates(
        self,
        feat_refs_deb: torch.Tensor,
        ref_masks: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        ref_prototype: torch.Tensor,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Find candidate target patches via forward and backward matching."""
        S = feat_refs_deb.shape[1]
        C = feat_tgt_deb.shape[1]
        tgt = feat_tgt_deb[0].reshape(C, -1)  # (C, hw)

        # Forward: positive similarity to the reference prototype(s)
        sim_fwd = self._proto_sim(tgt, ref_prototype).reshape(h, w)
        forward_mask = sim_fwd > 0
        if forward_mask.sum() == 0:
            forward_mask = sim_fwd > float(torch.quantile(sim_fwd, 0.9))

        # Backward: nearest reference patch for each target patch
        best_sims, best_in_mask = [], []
        for m in range(S):
            ref_m = feat_refs_deb[0, m]
            Hs, Ws = ref_m.shape[-2:]
            sim_t_to_r = tgt.T @ ref_m.reshape(C, -1)  # (hw, HsWs)
            ref_mask_m = downsample_mask(ref_masks[m:m+1], Hs, Ws).reshape(-1)
            if self.bw_knn > 1 or self.bw_csls_k > 0:
                # [Ours, round 19] Backward matching with (a) hubness correction from
                # bilingual lexicon induction (CSLS, Conneau et al. ICLR'18): a reference
                # patch that is close to MANY target patches (a "hub") is penalised by its
                # mean similarity to its k nearest target patches; and (b) patch-based
                # label fusion from multi-atlas medical segmentation (Coupe et al. 2011):
                # instead of the label of the single nearest reference patch, a
                # softmax-weighted vote of the k nearest reference patches.
                score = sim_t_to_r.float()
                if self.bw_csls_k > 0:
                    hub = score.topk(min(self.bw_csls_k, score.shape[0]), dim=0).values.mean(0)  # (HsWs,)
                    score = score - 0.5 * hub[None]       # = (2 cos - r_T) / 2; r_R(t) is constant per row
                best_sim = sim_t_to_r.max(dim=1).values
                if self.bw_knn > 1:
                    v, i = score.topk(min(self.bw_knn, score.shape[1]), dim=1)
                    vote = (torch.softmax(v / self.bw_temp, dim=1) * ref_mask_m[i].float()).sum(1)
                    in_mask = vote > 0.5
                else:
                    in_mask = ref_mask_m[score.argmax(dim=1)]
                best_sims.append(best_sim)
                best_in_mask.append(in_mask)
                continue
            best_sim, best_idx = sim_t_to_r.max(dim=1)
            best_sims.append(best_sim)
            best_in_mask.append(ref_mask_m[best_idx])
        best_sims = torch.stack(best_sims)        # (S, hw)
        best_in_mask = torch.stack(best_in_mask)  # (S, hw)

        if self.kshot_backward == 'pooled':
            # NN over the union of all reference patches
            winner = best_sims.argmax(dim=0)
            backward_mask = best_in_mask.gather(0, winner[None])[0]
        else:
            votes = best_in_mask.to(torch.int32).sum(dim=0)
            backward_mask = votes >= math.ceil(S / 2)

        if getattr(self, 'no_backward', False):
            # [Ours, round 10 analysis] relaxed candidates: forward matching only
            return forward_mask
        return forward_mask & backward_mask.reshape(h, w)

    # ──────── Seed selection and cluster aggregation ────────

    def _seed_and_aggregate(
        self,
        candidate_mask: torch.Tensor,
        cluster_labels: torch.Tensor,
        cluster_protos: torch.Tensor,
        K: int,
        ref_prototype: torch.Tensor,
        feat_tgt: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        h: int,
        w: int,
    ) -> torch.Tensor:
        """Select the seed cluster and aggregate remaining clusters."""
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask

        matched_ids, n_pixels = cluster_labels[matched_mask].unique(return_counts=True)

        # Area weighting
        all_areas = cluster_labels[cluster_labels >= 0].unique(return_counts=True)[1]
        per_cluster = torch.zeros(K, device=cluster_labels.device)
        per_cluster[matched_ids] = n_pixels.float()
        area_weights = per_cluster / all_areas

        # Seed selection: cluster with highest cross-image similarity
        if self.seed_mode == 'patchmax':
            # [Ours] seed = cluster of the single most similar candidate patch
            C_ = feat_tgt_deb.shape[1]
            ps = self._proto_sim(feat_tgt_deb[0].reshape(C_, -1), ref_prototype).reshape(h, w)
            ps = ps.masked_fill(~matched_mask, -2.0)
            seed_id = int(cluster_labels.reshape(-1)[int(ps.reshape(-1).argmax())].item())
        else:
            protos_matched = cluster_protos[matched_ids]
            cross_sim_matched = self._proto_sim(protos_matched.T, ref_prototype)
            seed_idx = int(torch.argmax(cross_sim_matched).item())
            r = getattr(self, 'seed_rank', 0)
            if r > 0:
                # [Ours, analysis] alternative seed hypothesis: r-th most similar cluster
                order = torch.argsort(cross_sim_matched, descending=True)
                seed_idx = int(order[min(r, len(order) - 1)].item())
            seed_id = matched_ids[seed_idx].item()

        # Intra-image similarity to seed (original feature space)
        C = feat_tgt.shape[1]
        feat_tgt_flat = feat_tgt[0].reshape(C, -1).permute(1, 0)
        protos_fn = compute_cluster_prototypes_fast if self.fast_ops else compute_cluster_prototypes
        orig_protos = protos_fn(feat_tgt_flat, cluster_labels.view(-1), K)
        intra_ref = orig_protos[seed_id]
        if self._intra_override is not None:
            # [Ours] SS round: intra-image similarity to the whole first prediction
            intra_ref = self._intra_override.to(orig_protos.dtype)
        intra_sim = torch.einsum('c,kc->k', intra_ref, orig_protos)

        # Cross-image similarity per cluster (debiased space)
        fg_sim = self._proto_sim(feat_tgt_deb[0].reshape(C, -1), ref_prototype).reshape(h, w)
        if self.fast_ops:
            cross_sim = cluster_mean(fg_sim.reshape(-1), cluster_labels.reshape(-1), K)
        else:
            cross_sim = torch.empty(K, device=fg_sim.device, dtype=fg_sim.dtype)
            for k in range(K):
                idx = (cluster_labels == k)
                cross_sim[k] = fg_sim[idx].mean() if idx.any() else 0.0

        # Combined score
        combined = cross_sim * intra_sim
        if self._bg_protos is not None:
            # [Ours] reject clusters closer to a reference-background prototype
            fg_p = self._proto_sim(cluster_protos.T.to(ref_prototype.dtype), ref_prototype)
            bg_p = (cluster_protos.float() @ self._bg_protos.T).max(dim=1).values
            reject = bg_p > fg_p.float() + self.bg_reject
            reject[seed_id] = False
            combined = combined.masked_fill(reject, 0.0)
        area_weights[seed_id] = 1.0
        combined *= area_weights

        final_mask = torch.zeros(h, w, dtype=torch.bool, device=cluster_labels.device)
        valid = cluster_labels >= 0
        final_mask[valid] = combined[cluster_labels[valid]] > self.merge_threshold
        return final_mask

    # ──────── Mask finalization ────────

    def _intra_propagate(self, mask: torch.Tensor) -> torch.Tensor:
        """[Ours, round 16] Intra-image label propagation on the patch grid.

        Confident foreground patches (prediction eroded by one patch) and confident background
        patches (>= 3 patches away from the prediction) are labelled seeds; every target patch
        takes a softmax(sim / temp)-weighted vote of its top-k most similar seeds (DINOv3
        features). Returns the soft map w * vote + (1 - w) * mask; the usual bilinear
        upsampling + 0.5 threshold (and CRF) then follow unchanged.
        """
        from scipy.ndimage import binary_erosion, distance_transform_edt
        mk = mask.bool().cpu().numpy()
        fg = binary_erosion(mk, iterations=1)
        bg = distance_transform_edt(~mk) >= 3
        if fg.sum() < 3 or bg.sum() < 3:
            return mask
        f = F.normalize(self._prop_feat.float(), dim=0)
        C, h, w = f.shape
        X = f.reshape(C, -1)
        idx = np.flatnonzero((fg | bg).reshape(-1))
        seeds = torch.from_numpy(idx).to(X.device)
        lab = torch.from_numpy(fg.reshape(-1)[idx].astype(np.float32)).to(X.device)
        v, i = (X.T @ X[:, seeds]).topk(min(self.intra_prop_k, len(idx)), dim=1)
        vote = (torch.softmax(v / self.intra_prop_temp, 1) * lab[i]).sum(1).reshape(h, w)
        return self.intra_prop_w * vote + (1 - self.intra_prop_w) * mask.float()

    def _finalize_mask(self, mask: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        """Upsample feature-resolution mask, optionally with CRF refinement."""
        H, W = tgt_image.shape[-2:]
        if self.intra_prop_w > 0 and self._prop_feat is not None:
            mask = self._intra_propagate(mask)
        if self.mask_refiner == 'pamr':
            mask = pamr_refine(tgt_image, mask, size=self.crf_size)
        if self.mask_refiner == 'crf':
            tgt_image_crf = F.interpolate(
                tgt_image, size=self._crf_size, mode='bilinear', align_corners=False
            )
            mask = upsample_mask(mask, *self._crf_size)
            mask = crf_refine(
                self._crf, self._crf_band_px, self._crf_p_core, tgt_image_crf, mask
            )
        if self.resize_to_orig_size:
            up = upsample_mask(mask, self._orig_tgt_size[0], self._orig_tgt_size[1])
        else:
            up = upsample_mask(mask, H, W)
        return up
