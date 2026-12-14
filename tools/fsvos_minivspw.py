"""Training-free few-shot VIDEO object segmentation on MiniVSPW with INSID3 (step 1: per-frame).

Protocol (follows VIPMT / TTI, nminivspw_pascal lists from MSiam/tti_fsvos):
  * fold i: classes = class_{split}_i.json; a class's videos = videos whose list lines contain it
  * every (class, video) pair is one query; 5 support (reference) images = one frame from each of
    5 OTHER videos of the same class, with the binary mask of that class
  * the WHOLE query video is segmented (frames without the class must come out empty)
  * metric at 240x424: per class, J (IoU; empty/empty = 1) and F (boundary, DAVIS) averaged
    over all frames of all its query videos, then averaged over the 5 classes
Deviation (documented): support frames are drawn among frames where the class is present
(VIPMT draws from all frames, so a support mask can be empty, which a training-free matcher
cannot use).

Step 1 = INSID3 on every frame independently; masks are saved (240x424, packed bits) so that
temporal fusion (step 2) can be done offline. The 5 reference images are encoded once per query.

Usage (insid3/, env insid3-ref):
  python tools/fsvos_minivspw.py --split val --fold 0 --out output/fsvos/val0_ssgate [--crf] [--max-videos N]
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, '.')
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import _build_encoder
from models.insid3 import INSID3
from tools.davis_metrics import db_eval_iou, db_eval_boundary

EVAL = (240, 424)
ap = argparse.ArgumentParser()
ap.add_argument('--split', default='val'); ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--root', default='data_ref/VSPW_480p/data')
ap.add_argument('--lists', default='data_ref/VSPW_lists/nminivspw_pascal')
ap.add_argument('--shots', type=int, default=5); ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--crf', action='store_true'); ap.add_argument('--max-videos', type=int, default=0)
ap.add_argument('--cfg', default='{"self_support":0.5,"ss_max_ref_drop":0.1}', help='INSID3 kwargs (json)')
ap.add_argument('--vss-from', default='', help='[Ours] Video Self-Support: pass-1 output dir (masks + stability)')
ap.add_argument('--vss-k', type=int, default=3, help='number of most-stable query frames added as references')
ap.add_argument('--vss-select', default='stab', choices=['stab', 'random', 'uniform'],
                help='how pseudo-reference frames are chosen (stab = ours; random / uniform = ablations)')
ap.add_argument('--vss-only', action='store_true',
                help='ablation: in pass 2 use ONLY the pseudo-references (drop the external supports) when any exist')
ap.add_argument('--video-tau-from', default='',
                help='[Ours, round 11] fix tau for the whole video to the most frequent per-frame tau of this pass-1 dir')
ap.add_argument('--vss-min-area', type=float, default=0.002, help='pseudo-reference must cover at least this fraction')
ap.add_argument('--vipmt-support', action='store_true',
                help='exact VIPMT sampling: support frame drawn from ALL frames; empty supports are dropped')
ap.add_argument('--back-score', action='store_true',
                help='[Ours] also save a back-projection score per frame: soft IoU between the 5 reference masks and the '
                     'prediction projected back onto them (used by fsvos_propfuse.py --score stab_back)')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(f'{a.out}/masks', exist_ok=True)

classes = {int(k): v for k, v in json.load(open(f'{a.lists}/class_{a.split}_{a.fold}.json')).items()}
seqs = OrderedDict((c, OrderedDict()) for c in classes)       # class -> video -> [frames with class]
for line in open(f'{a.lists}/{a.split}_{a.fold}.txt'):
    v, f = line.split()
    stem = os.path.basename(f)[:-4]
    m = np.array(Image.open(f'{a.root}/{v}/mask/{stem}.png'))
    for c in np.unique(m):
        if int(c) in seqs:
            seqs[int(c)].setdefault(v, []).append(stem)


class CachedRefINSID3(INSID3):
    """Encodes the reference images once per query video; only the target is encoded per frame."""
    _ref_cache = None

    def _extract_features(self, imgs):
        S = imgs.shape[1] - 1
        if self._ref_cache is None:
            self._ref_cache = super()._extract_features(imgs[:, :S])
        return torch.cat([self._ref_cache, super()._extract_features(imgs[:, S:])], dim=1)


cfg = json.loads(a.cfg)
if a.back_score:
    cfg['back_score'] = True
enc = _build_encoder('large').cuda().eval()
model = CachedRefINSID3(encoder=enc, resize_to_orig_size=False, fast_ops=True, cluster_method='scipy',
                        mask_refiner='crf' if a.crf else None, **cfg)
res_path = f'{a.out}/results.json'
res = json.load(open(res_path)) if os.path.exists(res_path) else {}
rng = random.Random(a.seed)
t0 = time.time()
with torch.no_grad():
    for c, vids in seqs.items():
        names = list(vids)
        for qi, q in enumerate(names):
            if a.max_videos and qi >= a.max_videos:
                break
            pool = [v for v in names if v != q] or [q]
            sup = rng.sample(pool * a.shots, a.shots) if len(pool) < a.shots else rng.sample(pool, a.shots)
            if a.vipmt_support:
                sup_frames = [(v, rng.choice(sorted(os.listdir(f'{a.root}/{v}/origin')))[:-4]) for v in sup]
            else:
                sup_frames = [(v, rng.choice(vids[v])) for v in sup]
            key = f'{c}/{q}'
            if key in res:
                continue
            model.reset_state(); model._ref_cache = None
            n_ref = 0
            for v, s in sup_frames:
                mk = np.array(Image.open(f'{a.root}/{v}/mask/{s}.png')) == c
                if not mk.any():
                    continue                     # only possible with --vipmt-support
                model.set_reference(Image.open(f'{a.root}/{v}/origin/{s}.jpg').convert('RGB'),
                                    Image.fromarray(mk.astype(np.uint8) * 255))
                n_ref += 1
            if n_ref == 0:                       # all five empty: fall back to a frame with the class
                v = sup[0]; s = rng.choice(vids[v])
                model.set_reference(Image.open(f'{a.root}/{v}/origin/{s}.jpg').convert('RGB'),
                                    Image.fromarray(((np.array(Image.open(f'{a.root}/{v}/mask/{s}.png')) == c) * 255).astype(np.uint8)))
            if a.vss_from:
                # [Ours] Video Self-Support: the K pass-1 frames with the most stable prediction
                # (stability = mean IoU between neighbouring dendrogram cuts, an unsupervised
                # quality score) become extra references, with their predicted masks.
                z = np.load(f'{a.vss_from}/masks/{c}_{q}.npz')
                pm = np.unpackbits(z['m'], axis=-1)[..., :EVAL[1]].astype(bool)
                st = z['stab'] if 'stab' in z else np.zeros(len(pm))
                ok = [t for t in np.argsort(-st) if pm[t].mean() >= a.vss_min_area]
                if a.vss_select == 'random':
                    ok = random.Random(hash(q) % 1000).sample(ok, len(ok))
                elif a.vss_select == 'uniform':
                    ok = sorted(ok); ok = [ok[int(i)] for i in np.linspace(0, len(ok) - 1, min(a.vss_k, len(ok)))] if ok else ok
                ok = ok[:a.vss_k]
                if a.vss_only and ok:
                    model.reset_state(); model._ref_cache = None
                for t in ok:
                    fr = str(z['frames'][t])
                    model.set_reference(Image.open(f'{a.root}/{q}/origin/{fr}').convert('RGB'),
                                        Image.fromarray(pm[t].astype(np.uint8) * 255))
            refs = (model._ref_images, model._ref_masks, model._orig_ref_size)   # segment() resets state
            frames = sorted(os.listdir(f'{a.root}/{q}/origin'))
            preds, J, Fs, stabs, taus, backs = [], [], [], [], [], []
            if a.video_tau_from:
                zt = np.load(f'{a.video_tau_from}/masks/{c}_{q}.npz')['tau']
                vals, cnt = np.unique(zt, return_counts=True)
                model.tau_select = None; model.tau = float(vals[cnt.argmax()])
            for fr in frames:
                model._ref_images, model._ref_masks, model._orig_ref_size = refs
                model.set_target(Image.open(f'{a.root}/{q}/origin/{fr}').convert('RGB'))
                p = model.segment()
                stabs.append(getattr(model, 'last_stab', 0.0)); taus.append(getattr(model, 'last_tau', model.tau)); backs.append(getattr(model, 'last_back', 0.0))
                p = F.interpolate(p[None, None].float(), size=EVAL, mode='nearest')[0, 0].bool().cpu().numpy()
                g = np.array(Image.open(f'{a.root}/{q}/mask/{fr[:-4]}.png').resize(EVAL[::-1], Image.NEAREST)) == c
                J.append(db_eval_iou(g, p)); Fs.append(db_eval_boundary(g, p)); preds.append(p)
            np.savez_compressed(f'{a.out}/masks/{c}_{q}.npz', m=np.packbits(np.stack(preds), axis=-1),
                                frames=np.array(frames), stab=np.array(stabs), tau=np.array(taus), back=np.array(backs), support=np.array([f'{v}/{s}' for v, s in sup_frames]))
            res[key] = dict(cls=c, n=len(frames), J=float(np.sum(J)), F=float(np.sum(Fs)),
                            support=[f'{v}/{s}' for v, s in sup_frames])
            json.dump(res, open(res_path, 'w'))
            print(f'{classes[c]:>22s} {q}: J {np.mean(J):.3f} F {np.mean(Fs):.3f} ({len(frames)} fr, {time.time() - t0:.0f}s)', flush=True)

per = {}
for c in classes:
    rs = [r for r in res.values() if r['cls'] == c]
    if rs:
        n = sum(r['n'] for r in rs)
        per[classes[c]] = (100 * sum(r['J'] for r in rs) / n, 100 * sum(r['F'] for r in rs) / n)
for k, (j, f) in per.items():
    print(f'{k:>28s}  J {j:5.1f}  F {f:5.1f}')
mj, mf = np.mean([v[0] for v in per.values()]), np.mean([v[1] for v in per.values()])
print(f'MEAN  J {mj:.1f}  F {mf:.1f}  J&F {(mj + mf) / 2:.1f}')
json.dump(dict(per_class=per, J=mj, F=mf, args=vars(a)), open(f'{a.out}/summary.json', 'w'), indent=1)
