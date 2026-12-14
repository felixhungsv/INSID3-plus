"""Round 15 (video): dense label propagation from the K most stable pass-1 frames, fused with
the Video Self-Support (pass-2) masks. Training-free, offline per video.

For each query video:
  * the K pseudo-reference frames = the same frames VSS used (most stable in pass 1, area >= 0.2%),
    with their pass-1 masks as soft labels on the 64x64 patch grid
  * every frame t: each patch takes its top-k most similar patches among the K frames (DINOv3
    ViT-L, 1024 input, L2-normalised features), softmax(sim / temp)-weighted vote of their labels
  * final = w * propagation + (1 - w) * VSS mask  > 0.5
Usage (insid3/): python tools/fsvos_propfuse.py --split val --fold 1 --w 0 0.3 0.5 0.7
"""
import argparse, json, os, sys, time
sys.path.insert(0, '.')
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import _build_encoder
from models.insid3 import INSID3
from tools.davis_metrics import db_eval_iou, db_eval_boundary

EVAL = (240, 424)
ap = argparse.ArgumentParser()
ap.add_argument('--split', default='val'); ap.add_argument('--fold', type=int, default=1)
ap.add_argument('--root', default='data_ref/VSPW_480p/data')
ap.add_argument('--pass1', default='output/fsvos/{split}{fold}_tsel')
ap.add_argument('--pass2', default='output/fsvos/{split}{fold}_vss5')
ap.add_argument('--k', type=int, default=5); ap.add_argument('--topk', type=int, default=20)
ap.add_argument('--temp', type=float, default=0.1); ap.add_argument('--w', type=float, nargs='+', default=[0, 0.3, 0.5, 0.7])
ap.add_argument('--loo-m', type=int, default=0,
                help='[Ours, round 17] take the M most stable frames, keep the K whose own mask agrees best with '
                     'the mask propagated to them from the other M-1 frames (leave-one-out consistency); 0 = off')
ap.add_argument('--with-support', action='store_true',
                help='[Ours, round 18] also use the 5 external support frames (ground-truth masks) as propagation sources')
ap.add_argument('--area-gamma', type=float, default=0.0,
                help='[Ours, round 21] trusted-frame score = stability * min(1, area / median candidate area) ** gamma, '
                     'so frames that cover only a part of the object (often MORE stable) are demoted; 0 = off (stability only)')
ap.add_argument('--score', default='stab', choices=['stab', 'stab_back'],
                help='[Ours] trusted-frame score: stab = stability (final setting so far); stab_back = stability * back-projection '
                     'score, i.e. the frame must also explain the KNOWN reference masks (pass 1 needs --back-score)')
ap.add_argument('--tag', default='')
a = ap.parse_args()
p1 = a.pass1.format(split=a.split, fold=a.fold); p2 = a.pass2.format(split=a.split, fold=a.fold)

m = INSID3(encoder=_build_encoder('large').cuda().eval(), resize_to_orig_size=False, fast_ops=True)
unpack = lambda z: np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)


@torch.no_grad()
def feats(frames, q):
    out = []
    for i in range(0, len(frames), 8):
        x = torch.cat([m._transform(Image.open(f'{a.root}/{q}/origin/{f}').convert('RGB'))[None] for f in frames[i:i + 8]]).cuda()
        out.append(F.normalize(m._extract_features(x[None])[0].float(), dim=1))      # (b, C, 64, 64)
    return torch.cat(out)


res = json.load(open(f'{p2}/results.json'))
acc = {w: {} for w in a.w}
t_feat = t_prop = 0.0; n_frames = 0
for n, key in enumerate(res):
    c, q = key.split('/')
    z1 = np.load(f'{p1}/masks/{c}_{q}.npz'); z2 = np.load(f'{p2}/masks/{c}_{q}.npz')
    m1, m2, frames = unpack(z1), unpack(z2), [str(f) for f in z1['frames']]
    score = z1['stab'] * z1['back'] if a.score == 'stab_back' else z1['stab']
    ok = [t for t in np.argsort(-score) if m1[t].mean() >= 0.002][:a.k]
    if ok and a.area_gamma > 0:
        cand = [t for t in np.argsort(-z1['stab']) if m1[t].mean() >= 0.002]
        med = np.median([m1[t].mean() for t in cand])
        ok = sorted(cand, key=lambda t: -z1['stab'][t] * min(1.0, m1[t].mean() / med) ** a.area_gamma)[:a.k]
    torch.cuda.synchronize(); t0 = time.time()
    f = feats(frames, q)                                                         # (T, C, h, w)
    torch.cuda.synchronize(); t_feat += time.time() - t0; t0 = time.time(); n_frames += len(frames)
    T, C, h, w = f.shape
    if ok and a.loo_m:
        cand = [t for t in np.argsort(-z1['stab']) if m1[t].mean() >= 0.002][:a.loo_m]
        if len(cand) > a.k:
            labs = F.interpolate(torch.from_numpy(m1[cand]).float()[:, None].cuda(), size=(h, w), mode='area')[:, 0]
            score = []
            for j, t in enumerate(cand):
                oth = [x for x in range(len(cand)) if x != j]
                R = f[[cand[x] for x in oth]].permute(1, 0, 2, 3).reshape(C, -1); L = labs[oth].reshape(-1)
                v, i = (f[t].reshape(C, -1).T @ R).topk(a.topk, dim=1)
                pr = (torch.softmax(v / a.temp, 1) * L[i]).sum(1) > 0.5
                own = labs[j].reshape(-1) > 0.5
                score.append(float((pr & own).sum() / max(float((pr | own).sum()), 1.0)))
            ok = [cand[j] for j in np.argsort(score)[::-1][:a.k]]
    if ok:
        lab = F.interpolate(torch.from_numpy(m1[ok]).float()[:, None].cuda(), size=(h, w), mode='area').reshape(-1)  # (K*h*w)
        ref = f[ok].permute(1, 0, 2, 3).reshape(C, -1)                           # (C, K*h*w)
        if a.with_support:
            sv = [str(x).split('/') for x in z1['support']]
            with torch.no_grad():
                xs = torch.cat([m._transform(Image.open(f'{a.root}/{v}/origin/{s_}.jpg').convert('RGB'))[None] for v, s_ in sv]).cuda()
                fs = F.normalize(m._extract_features(xs[None])[0].float(), dim=1)
            ls = torch.cat([F.interpolate(torch.from_numpy((np.array(Image.open(f'{a.root}/{v}/mask/{s_}.png')) == int(c)).astype(np.float32))[None, None].cuda(),
                                          size=(h, w), mode='area').reshape(-1) for v, s_ in sv])
            ref = torch.cat([ref, fs.permute(1, 0, 2, 3).reshape(C, -1)], 1); lab = torch.cat([lab, ls])
        prop = []
        for t in range(T):
            s = f[t].reshape(C, -1).T @ ref                                     # (hw, Khw)
            v, i = s.topk(a.topk, dim=1)
            prop.append((torch.softmax(v / a.temp, 1) * lab[i]).sum(1).reshape(1, 1, h, w))
        prop = F.interpolate(torch.cat(prop), size=EVAL, mode='bilinear', align_corners=False)[:, 0].cpu().numpy()
    else:
        prop = m2.astype(np.float32)
    t_prop += time.time() - t0
    g = np.stack([np.array(Image.open(f'{a.root}/{q}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == int(c) for fr in frames])
    for wt in a.w:
        p = (wt * prop + (1 - wt) * m2) > 0.5
        r = acc[wt].setdefault(int(c), [0.0, 0.0, 0])
        r[0] += sum(db_eval_iou(g[t], p[t]) for t in range(T)); r[1] += sum(db_eval_boundary(g[t], p[t]) for t in range(T)); r[2] += T
    if (n + 1) % 20 == 0:
        print(n + 1, '/', len(res), flush=True)
print(f'time per frame: encoding {1000 * t_feat / n_frames:.0f} ms, propagation {1000 * t_prop / n_frames:.0f} ms')
for wt in a.w:
    J = np.mean([100 * v[0] / v[2] for v in acc[wt].values()]); Fm = np.mean([100 * v[1] / v[2] for v in acc[wt].values()])
    print(f'{a.split}{a.fold} {a.tag} k={a.k} loo={a.loo_m} ag={a.area_gamma}  w={wt}:  J {J:.1f}  F {Fm:.1f}  J&F {(J + Fm) / 2:.1f}')
