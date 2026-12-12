"""Area-weighted local reference matching on debiased DINO features."""
import torch
import torch.nn.functional as F


def local_mask(reference: torch.Tensor, target: torch.Tensor, foreground: torch.Tensor):
    """Return a patch mask for a single reference, or None for a degenerate mask."""
    if not foreground.any() or foreground.all():
        return None
    c, h, w = reference.shape
    ref = F.normalize(reference.float(), dim=0)
    query = F.normalize(target.float().flatten(1).T, dim=1)
    # Pad only the bottom/right. Padded patches have zero mass in both classes.
    def pool(x):
        return F.avg_pool2d(F.pad(x, (0, w % 2, 0, h % 2)), 2).flatten(1).T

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
    return (prob > 0.5).reshape(h, w)
