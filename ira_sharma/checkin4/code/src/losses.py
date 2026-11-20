"""Masked supervised losses and H2/H3 spatial energies."""
import numpy as np
import torch.nn.functional as F

def bce_dice_loss(logits, target, usable):
    logits, target = (logits[usable], target[usable])
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return bce + (1 - dice)

def bce_loss(logits, target, usable):
    return F.binary_cross_entropy_with_logits(logits[usable], target[usable])

def spatial_penalty(logits, inputs, usable, edge_aware, sigma):
    p = logits.sigmoid()
    numerator = logits.new_zeros(())
    denominator = logits.new_zeros(())
    for a, b in [(np.s_[:, :, :-1], np.s_[:, :, 1:]), (np.s_[:, :-1, :], np.s_[:, 1:, :])]:
        valid = usable[a] & usable[b]
        w = valid.to(p.dtype)
        if edge_aware:
            xa = inputs[a[0], slice(None), *a[1:]]
            xb = inputs[b[0], slice(None), *b[1:]]
            distance_sq = (xa - xb).square().mean(dim=1)
            w = w * torch.exp(-distance_sq / (2 * sigma ** 2))
        numerator = numerator + (w * (p[a] - p[b]).abs()).sum()
        denominator = denominator + w.sum()
    return numerator / denominator.clamp_min(1e-08)
