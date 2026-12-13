"""Area-weighted local reference matching on debiased DINO features."""
import torch
import torch.nn.functional as F


def _probability(ref, query, foreground, stride):
    """Area-weighted foreground vote from normalized CxHxW and HWxC features."""
    _, h, w = ref.shape
    padding = (0, -w % stride, 0, -h % stride)

    def pool(x):
        return F.avg_pool2d(F.pad(x, padding), stride).flatten(1).T

    prototypes, areas = [], []
    for mask in (foreground, ~foreground):
        area = pool(mask[None].float()).flatten()
        valid = area > 0
        prototypes.append(F.normalize(pool(ref * mask)[valid], dim=1))
        areas.append(area[valid])

    bank = torch.cat(prototypes)
    mass = torch.cat(areas)
    mass = mass / mass.sum()
    n = len(areas[0])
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
    return _probability(ref, query, foreground, 2) > 0.5


def _cycle_choice(ref, query, foreground, mg):
    """Return the candidate that best reconstructs the known reference mask."""
    local, fine, coarse = [
        _probability(ref, query, foreground, k).logit(eps=1e-6) for k in (2, 1, 4)
    ]
    prior = 1.5 * (2 * mg.float() - 1)
    area_logit = foreground.float().mean().logit()
    candidates = [mg, local > 0, local + prior > 0]
    candidates.extend(local + prior - alpha * area_logit > 0 for alpha in (0.25, 0.5, 1.0))
    candidates.extend([fine + prior > 0, coarse + prior > 0, (fine + local + coarse) / 3 + prior > 0])

    # Reuse one reference-to-target attention matrix for all nine masks.
    attention = (ref.flatten(1).T @ query.T / 0.045).softmax(dim=1)
    back = attention @ torch.stack(candidates).flatten(1).T.float()
    truth = foreground.flatten()[:, None].float()
    intersection = (back * truth).sum(0)
    union = back.sum(0) + truth.sum() - intersection
    scores = intersection / union.clamp_min(1)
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
    """Select and refine a one-shot patch mask before upsampling or CRF."""
    if not foreground.any() or foreground.all() or not mg.any() or mg.all():
        return mg
    ref = F.normalize(reference.float(), dim=0)
    query = F.normalize(target.float().flatten(1).T, dim=1)
    choice = _cycle_choice(ref, query, foreground, mg)
    return _refine(target, mg, choice)
