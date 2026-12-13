"""Model construction utilities for INSID3."""

import torch

from models.insid3 import INSID3

_HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
}

_WEIGHTS = {
    "small": "pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


def _build_encoder(model_size: str = "large"):
    return torch.hub.load(
        "facebookresearch/dinov3",
        _HUB_NAMES[model_size],
        weights=_WEIGHTS[model_size],
    )


def build_insid3(
    *,
    model_size: str = "large",
    image_size: int = 1024,
    svd_components: int = 500,
    tau: float = 0.6,
    merge_threshold: float = 0.2,
    mask_refiner: str = "bilinear",
    crf_size: int = 640,
    resize_to_orig_size: bool = True,
    device: str = "cuda",
    **ext_kwargs,
):
    """ext_kwargs: project extensions (cluster_method, fast_ops, kshot_proto,
    kshot_backward, profile); see models/insid3.py."""
    encoder = _build_encoder(model_size)
    model = INSID3(
        encoder=encoder,
        image_size=image_size,
        svd_components=svd_components,
        tau=tau,
        merge_threshold=merge_threshold,
        mask_refiner=mask_refiner,
        crf_size=crf_size,
        resize_to_orig_size=resize_to_orig_size,
        device=device,
        **ext_kwargs,
    )
    for param in model.parameters():
        param.requires_grad = False
    return model


def build_insid3_from_args(args):
    return build_insid3(
        model_size=args.model_size,
        image_size=args.image_size,
        svd_components=int(args.svd_comps),
        tau=args.tau,
        merge_threshold=args.merge_thresh,
        mask_refiner=('pamr' if getattr(args, 'pamr', False) else
                      'crf' if getattr(args, 'crf_mask_refinement', False) else 'bilinear'),
        crf_size=args.crf_size,
        resize_to_orig_size=False,
        device=args.device,
        cluster_method=getattr(args, 'cluster_method', 'dense'),
        fast_ops=getattr(args, 'fast_ops', False),
        kshot_proto=getattr(args, 'kshot_proto', 'mean'),
        kshot_backward=getattr(args, 'kshot_backward', 'vote'),
        profile=getattr(args, 'profile', False),
        tta_flip=getattr(args, 'tta_flip', False),
        feat_layers=getattr(args, 'feat_layers', None),
        self_support=getattr(args, 'self_support', 0.0),
        self_support_iters=getattr(args, 'self_support_iters', 1),
        bg_reject=getattr(args, 'bg_reject', -1.0),
        tau_ensemble=getattr(args, 'tau_ensemble', None),
        cycle_semantic=getattr(args, "cycle_semantic", False),
        local_matching=getattr(args, "local_matching", False),
        basis_eval=getattr(args, 'basis_eval', False),
        tau_select=getattr(args, 'tau_select', None),
        tau_stab_q=getattr(args, 'tau_stab_q', 0.95),
        intra_prop_w=getattr(args, 'intra_prop_w', 0.0),
        split_sep=getattr(args, 'split_sep', None),
        split_dsim=getattr(args, 'split_dsim', 0.15),
        ss_erode=getattr(args, 'ss_erode', 0),
        adaptive_rho=getattr(args, 'adaptive_rho', 0.0),
        adaptive_tau=getattr(args, 'adaptive_tau', 0.75),
        seed_mode=getattr(args, 'seed_mode', 'proto'),
        ss_weighted=getattr(args, 'ss_weighted', False),
        ss_min_patches=getattr(args, 'ss_min_patches', 0),
        ss_max_growth=getattr(args, 'ss_max_growth', 0.0),
        ss_intra=getattr(args, 'ss_intra', False),
        ss_ref_min=getattr(args, 'ss_ref_min', None),
        ss_area0=getattr(args, 'ss_area0', 0.0),
        ss_max_ref_drop=getattr(args, 'ss_max_ref_drop', None),
    )
