"""Command-line arguments for INSID3 inference."""

import argparse

SUPPORTED_DATASETS = [
    "coco", "lvis", "pascal_part", "paco_part",
    "isaid", "isic", "lung", "suim", "permis",
    # extra benchmarks not used in the paper
    "pascal5i", "fss1000", "deepglobe", "perseg", "kvasir",
]


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("INSID3 inference", add_help=False)

    # Model
    matching = parser.add_mutually_exclusive_group()
    matching.add_argument(
        "--cycle-semantic", action="store_true",
        help="SS + leak gate + four-cut MG, then cycle selection and semantic refinement (one or more references)",
    )
    matching.add_argument(
        "--local-matching", action="store_true",
        help="1-shot local foreground/background voting instead of cluster aggregation and SS",
    )
    parser.add_argument(
        "--model-size",
        default="large",
        choices=["small", "base", "large"],
        help="DINOv3 backbone size",
    )
    parser.add_argument(
        "--image-size",
        default=1024,
        type=int,
        help="Input image resolution",
    )
    parser.add_argument(
        "--crf-mask-refinement",
        action="store_true",
        help="Enable CRF-based mask refinement.",
    )
    parser.add_argument(
        "--crf-size",
        default=640,
        type=int,
        help="Spatial resolution used for CRF mask refinement.",
    )

    # Episode
    parser.add_argument(
        "--shots",
        default=1,
        type=int,
        help="Number of reference images (shots)",
    )

    # Hyperparameters
    parser.add_argument(
        "--svd-comps",
        default=500,
        type=int,
        help="Number of SVD components for positional debiasing",
    )
    parser.add_argument(
        "--tau",
        default=0.6,
        type=float,
        help="Clustering distance threshold",
    )
    parser.add_argument(
        "--merge-thresh",
        default=0.2,
        type=float,
        help="Cluster aggregation threshold",
    )

    # Project extensions (defaults = original INSID3)
    parser.add_argument(
        "--cluster-method",
        default="dense",
        choices=["dense", "scipy", "pooled", "grid"],
        help="dense: original sklearn clustering; scipy: same partition, faster; pooled: 2x2-pooled clustering + re-assignment; grid: spatially-constrained (rejected)",
    )
    parser.add_argument(
        "--fast-ops",
        action="store_true",
        help="Vectorized per-cluster statistics (output-identical, faster)",
    )
    parser.add_argument(
        "--kshot-proto",
        default="mean",
        choices=["mean", "max"],
        help="k-shot prototype fusion: mean (original) or max over per-shot prototypes (ours)",
    )
    parser.add_argument(
        "--kshot-backward",
        default="vote",
        choices=["vote", "pooled"],
        help="k-shot backward matching: majority vote (original) or pooled NN (ours)",
    )
    parser.add_argument(
        "--pamr",
        action="store_true",
        help="PAMR mask refinement (Araslanov & Roth, CVPR'20) at --crf-size resolution (ours)",
    )
    parser.add_argument(
        "--ss-ref-min",
        default=None,
        type=float,
        help="Reference-consistency (ours): self-support may only add clusters whose similarity to the reference prototype exceeds this",
    )
    parser.add_argument(
        "--tau-select",
        default=None, type=float, nargs='+',
        help="Stability-selected granularity (ours): cut the dendrogram at these taus and keep the coarsest stable cut",
    )
    parser.add_argument(
        "--intra-prop-w",
        default=0.0, type=float,
        help="Intra-image label propagation weight (ours, round 16); 0 = off",
    )
    parser.add_argument(
        "--split-sep",
        default=None, type=float,
        help="Split test on the final mask (ours, round 25): split if the 2-means halves have cos < this; None = off",
    )
    parser.add_argument(
        "--split-dsim",
        default=0.15, type=float,
        help="Split test: keep the reference-like half only if its reference similarity is higher by more than this",
    )
    parser.add_argument(
        "--tau-stab-q",
        default=0.95, type=float,
        help="Stability threshold for --tau-select (mean IoU with neighbouring cuts)",
    )
    parser.add_argument(
        "--ss-max-ref-drop",
        default=None,
        type=float,
        help="Leak gate (ours): undo self-support if the added region's reference similarity is lower than the core's by more than this",
    )
    parser.add_argument(
        "--ss-area0",
        default=0.0,
        type=float,
        help="Size-adaptive beta (ours): beta *= min(1, first-mask area fraction / area0); 0 = off",
    )
    parser.add_argument(
        "--ss-intra",
        action="store_true",
        help="In the self-support round, measure intra-image similarity to the first prediction instead of the seed cluster (ours)",
    )
    parser.add_argument(
        "--ss-max-growth",
        default=0.0,
        type=float,
        help="Leak guard (ours): reject self-support if it grows the mask more than this factor; 0 = off",
    )
    parser.add_argument(
        "--ss-min-patches",
        default=0,
        type=int,
        help="Only apply self-support if the first prediction covers >= this many patches (ours)",
    )
    parser.add_argument(
        "--ss-weighted",
        action="store_true",
        help="Weight self-support patches by their similarity to the reference (ours)",
    )
    parser.add_argument(
        "--seed-mode",
        default="proto",
        choices=["proto", "patchmax"],
        help="Seed selection: cluster prototype similarity (original) or most similar candidate patch (ours)",
    )
    parser.add_argument(
        "--adaptive-rho",
        default=0.0,
        type=float,
        help="Adaptive granularity (ours): use the finer cut if candidate fraction of the seed cluster < rho; 0 = off",
    )
    parser.add_argument(
        "--adaptive-tau",
        default=0.75,
        type=float,
        help="Finer clustering threshold used by adaptive granularity",
    )
    parser.add_argument(
        "--ss-erode",
        default=0,
        type=int,
        help="Erode the first prediction by this many patches before building the self-support prototype (ours)",
    )
    parser.add_argument(
        "--basis-eval",
        action="store_true",
        help="Build the positional (debiasing) basis with the encoder in eval mode, so RoPE coordinate augmentation is off and the basis no longer depends on the seed (fix; default = official behaviour)",
    )
    parser.add_argument(
        "--tau-ensemble",
        default=None,
        type=float,
        nargs="+",
        help="Cut one dendrogram at several tau and majority-vote the masks (ours)",
    )
    parser.add_argument(
        "--bg-reject",
        default=-1.0,
        type=float,
        help="Margin for rejecting clusters closer to reference-background prototypes (ours); <0 = off",
    )
    parser.add_argument(
        "--self-support",
        default=0.0,
        type=float,
        help="Weight of the target self-prototype (SSP-style refinement, ours); 0 = off",
    )
    parser.add_argument(
        "--self-support-iters",
        default=1,
        type=int,
        help="Number of self-support refinement rounds",
    )
    parser.add_argument(
        "--feat-layers",
        default=None,
        type=int,
        nargs="+",
        help="Block indices whose normalized features are averaged (ours); default: last block only",
    )
    parser.add_argument(
        "--tta-flip",
        action="store_true",
        help="Horizontal-flip test-time augmentation of DINOv3 features (ours)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Record per-stage timings and report their mean",
    )
    parser.add_argument(
        "--max-episodes",
        default=0,
        type=int,
        help="Evaluate only the first N episodes (0 = all)",
    )

    parser.add_argument(
        "--coco-split",
        default="val",
        choices=["val", "trn"],
        help="COCO-20i split: val (test episodes) or trn (base classes, for tuning only)",
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        default="coco",
        choices=SUPPORTED_DATASETS,
        help="Dataset for evaluation",
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Root directory of datasets",
    )
    parser.add_argument(
        "--fold",
        default=0,
        type=int,
        help="Fold index: for COCO, LVIS, iSAID, PASCAL-Part, PACO-Part",
    )

    # Runtime
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for logs and results",
    )
    parser.add_argument(
        "--exp-name",
        default="insid3-coco",
        help="Run name",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--seed",
        default=0,
        type=int,
        help="Random seed",
    )
    parser.add_argument(
        "--num-workers",
        default=0,
        type=int,
        help="Number of data loading workers",
    )

    return parser
