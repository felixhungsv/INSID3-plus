"""Choose a representative frame, then propagate one user-provided binary mask.

Run as python -m tools.one_frame from the repository root. The input .npz
is the first-pass file written by tools/fsvos_minivspw.py.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import _build_encoder
from models.insid3 import INSID3


def patch_labels(masks):
    return F.interpolate(masks[:, None].float(), (64, 64), mode="area").flatten(1)


def propagate(features, ids, masks, fallback):
    """features are normalized [T,C,4096]; masks contain only the source frames."""
    if not len(ids) or not masks.any():
        return fallback
    bank = features[ids].transpose(0, 1).flatten(1)
    labels = patch_labels(masks).flatten()
    scores = []
    for x in features:
        v, j = (x.T @ bank).topk(20, dim=1)
        scores.append(((v / 0.1).softmax(1) * labels[j]).sum(1))
    probability = F.interpolate(
        torch.stack(scores).reshape(-1, 1, 64, 64), fallback.shape[-2:],
        mode="bilinear", align_corners=False,
    )
    return probability[:, 0] > 0.5


def choose_frame(features, initial, stability):
    """No query ground truth is used for recommendation."""
    candidates = torch.where(initial.float().mean((1, 2)) >= 0.002)[0]
    ids = candidates[stability[candidates].argsort(descending=True)[:5]]
    baseline = propagate(features, ids, initial[ids], initial)
    labels = patch_labels(initial | baseline)
    vectors = F.normalize((features @ labels[:, :, None]).squeeze(-1), dim=1)
    coverage = (vectors @ vectors.T).clamp_min(0).mean(1)
    return int(coverage.argmax()), baseline


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pass1", type=Path)
    parser.add_argument("frames", type=Path, help="Directory of query frame images")
    parser.add_argument("--mask", type=Path, help="Binary PNG, nonzero = foreground")
    parser.add_argument("--index", type=int, help="Override the recommended zero-based index")
    parser.add_argument("--output", type=Path, default=Path("output/one_frame.npz"))
    args = parser.parse_args()
    with np.load(args.pass1) as data:
        frames = data["frames"].astype(str)
        initial = torch.from_numpy(np.unpackbits(data["m"], axis=-1)[..., :424]).bool().cuda()
        stability = torch.tensor(data["stab"], device="cuda")
    if initial.shape != (len(frames), 240, 424) or len(stability) != len(frames):
        parser.error("Expected a 240 x 424 pass-one mask and stability per frame")
    model = INSID3(encoder=_build_encoder("large").cuda().eval(), fast_ops=True).eval()
    maps = []
    for start in range(0, len(frames), 5):
        batch = []
        for name in frames[start:start + 5]:
            with Image.open(args.frames / name) as image:
                batch.append(model._transform(image.convert("RGB")))
        maps.append(model._extract_features(torch.stack(batch).cuda()[None])[0])
    features = F.normalize(torch.cat(maps).float().flatten(2), dim=1)
    idx, baseline = choose_frame(features, initial, stability)
    if args.index is not None:
        idx = args.index
    if not 0 <= idx < len(frames):
        parser.error("Index out of bounds")
    print(f"Frame {idx}: {frames[idx]}")
    if args.mask is None:
        return
    with Image.open(args.mask) as image:
        mask = np.array(image.convert("L").resize((424, 240), Image.NEAREST)) > 0
    supplied = torch.from_numpy(mask).to(features.device)
    result = propagate(features, [idx], supplied[None], baseline).clone()
    result[idx] = supplied
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, frames=frames, index=idx,
                        before=baseline.cpu().numpy(), after=result.cpu().numpy())


if __name__ == "__main__":
    main()
