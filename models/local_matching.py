"""Area-weighted local reference matching on debiased DINO features.

References are (S, C, H, W) features with (S, H, W) foreground masks; a single (C, H, W) reference
is also accepted and gives exactly the one-shot result.
"""
import torch
import torch.nn.functional as F


def _probability(refs, query, foregrounds, stride):
    """Area-weighted foreground vote from normalized SxCxHxW and HWxC features.

    The blocks of all references form one bank: every reference has the same total area, so each
    block votes with its own area and no reference outweighs another.
    """
    _, _, h, w = refs.shape
    padding = (0, -w % stride, 0, -h % stride)

    def pool(x):
        return F.avg_pool2d(F.pad(x, padding), stride).flatten(1).T

    prototypes, areas = ([], []), ([], [])
    for ref, foreground in zip(refs, foregrounds):
        for side, mask in enumerate((foreground, ~foreground)):
            area = pool(mask[None].float()).flatten()
            valid = area > 0
            prototypes[side].append(F.normalize(pool(ref * mask)[valid], dim=1))
            areas[side].append(area[valid])

    bank = torch.cat(prototypes[0] + prototypes[1])
    mass = torch.cat(areas[0] + areas[1])
    mass = mass / mass.sum()
    n = sum(len(a) for a in areas[0])
    # Subtract the same constant from both logits for numerical stability.
    kernel = ((query @ bank.T - 1) / 0.045).exp()
    prob = (kernel[:, :n] @ mass[:n]) / (kernel @ mass).clamp_min(1e-20)
    return prob.reshape(h, w)


def local_mask(reference: torch.Tensor, target: torch.Tensor, foreground: torch.Tensor):
    """Original single-reference voting mode."""
    if not foreground.any() or foreground.all():
        return None
    ref = F.normalize(reference.float(), dim=0)
    query = F.normalize(target.float().flatten(1).T, dim=1)
    return _probability(ref[None], query, foreground[None], 2) > 0.5


def back_projection_iou(refs, query, foregrounds, masks):
    """Soft IoU between each reference mask and each target mask attended back to that reference.

    Returns an (S, M) tensor for M target masks (M x H x W, bool).
    """
    flat = masks.flatten(1).T.float()
    scores = []
    for ref, foreground in zip(refs, foregrounds):
        # Reuse one reference-to-target attention matrix for all masks.
        attention = (ref.flatten(1).T @ query.T / 0.045).softmax(dim=1)
        back = attention @ flat
        truth = foreground.flatten()[:, None].float()
        intersection = (back * truth).sum(0)
        union = back.sum(0) + truth.sum() - intersection
        scores.append(intersection / union.clamp_min(1))
    return torch.stack(scores)


def _cycle_choice(refs, query, foregrounds, mg):
    """Return the candidate that best reconstructs the known reference masks (mean over references)."""
    local, fine, coarse = [
        _probability(refs, query, foregrounds, k).logit(eps=1e-6) for k in (2, 1, 4)
    ]
    prior = 1.5 * (2 * mg.float() - 1)
    area_logit = foregrounds.float().mean().logit()
    candidates = [mg, local > 0, local + prior > 0]
    candidates.extend(local + prior - alpha * area_logit > 0 for alpha in (0.25, 0.5, 1.0))
    candidates.extend([fine + prior > 0, coarse + prior > 0, (fine + local + coarse) / 3 + prior > 0])
    scores = back_projection_iou(refs, query, foregrounds, torch.stack(candidates)).mean(0)
    return candidates[int(scores.argmax())]


def _refine(target, mg, choice):
    """Only replace disputed patches supported by the target's own features."""
    fg = mg & choice
    bg = ~mg & ~choice
    if fg.any() and bg.any():
        q = F.normalize(target.float(), dim=0)

        def prototype(mask):
            return F.normalize((q * mask).sum((1, 2)), dim=0)

        margin = torch.einsum('chw,c->hw', q, prototype(fg) - prototype(bg))
        accept = (margin > 0) == choice
    else:
        # Missing a consensus class: allow edits only along the MG boundary.
        def dilate(mask):
            return F.max_pool2d(mask[None].float(), 3, 1, 1)[0].bool()

        accept = dilate(mg) & dilate(~mg)
    return torch.where(accept, choice, mg)


@torch.no_grad()
def cycle_semantic_mask(reference: torch.Tensor, target: torch.Tensor,
                        foreground: torch.Tensor, mg: torch.Tensor) -> torch.Tensor:
    """Select and refine a patch mask before upsampling or CRF, from one or several references."""
    if reference.dim() == 3:
        reference, foreground = reference[None], foreground[None]
    usable = [bool(m.any() and not m.all()) for m in foreground]
    if not any(usable) or not mg.any() or mg.all():
        return mg
    refs, foreground = F.normalize(reference[usable].float(), dim=1), foreground[usable]
    query = F.normalize(target.float().flatten(1).T, dim=1)
    choice = _cycle_choice(refs, query, foreground, mg)
    return _refine(target, mg, choice)
