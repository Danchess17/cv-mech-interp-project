"""Selectivity × magnitude channel grid (Leavitt et al. 2022), equal-count 2×2 cells."""
from __future__ import annotations

from typing import Dict, List

import torch

from models import STAGE_NAMES, CifarResNet18

CELL_NAMES = [
    'hi_sel_hi_mag',
    'hi_sel_lo_mag',
    'lo_sel_hi_mag',
    'lo_sel_lo_mag',
]


@torch.no_grad()
def channel_stats(model: CifarResNet18, loader, device, max_images=2000):
    """Per-site per-channel mean activation on true class vs others, plus overall mag."""
    model.eval()
    sums_cls: Dict[str, torch.Tensor] = {}
    sums_oth: Dict[str, torch.Tensor] = {}
    n_cls: Dict[str, torch.Tensor] = {}
    n_oth: Dict[str, torch.Tensor] = {}
    n = 0
    for imgs, y in loader:
        imgs, y = imgs.to(device), y.to(device)
        _, cache = model.forward_cache(imgs)
        for bi in range(imgs.size(0)):
            yi = int(y[bi])
            for site in STAGE_NAMES:
                maps = cache[site][bi].mean(dim=(1, 2))  # C
                c = maps.numel()
                if site not in sums_cls:
                    sums_cls[site] = torch.zeros(10, c, device=device)
                    sums_oth[site] = torch.zeros(10, c, device=device)
                    n_cls[site] = torch.zeros(10, device=device)
                    n_oth[site] = torch.zeros(10, device=device)
                sums_cls[site][yi] += maps
                n_cls[site][yi] += 1
                mask = torch.ones(10, dtype=torch.bool, device=device)
                mask[yi] = False
                sums_oth[site][mask] += maps
                n_oth[site][mask] += 1
            n += 1
            if n >= max_images:
                break
        if n >= max_images:
            break
    stats = {}
    for site in STAGE_NAMES:
        mean_c = sums_cls[site] / n_cls[site].clamp_min(1).unsqueeze(1)
        mean_o = sums_oth[site] / n_oth[site].clamp_min(1).unsqueeze(1)
        sel = (mean_c - mean_o).mean(0).cpu()
        mag = ((mean_c + mean_o) / 2).mean(0).cpu()
        stats[site] = {'selectivity': sel, 'magnitude': mag}
    return stats


def equal_count_2x2(sel: torch.Tensor, mag: torch.Tensor) -> Dict[str, List[int]]:
    """Split channels into 4 equal groups: median sel × median mag (within sel half)."""
    c = sel.numel()
    order_sel = torch.argsort(sel)
    half = c // 2
    hi_sel = order_sel[half:]
    lo_sel = order_sel[:half]

    def mag_split(idx):
        m = mag[idx]
        inner = torch.argsort(m)
        h = idx.numel() // 2
        lo = idx[inner[:h]].tolist()
        hi = idx[inner[h:]].tolist()
        return hi, lo

    hi_hi, hi_lo = mag_split(hi_sel)
    lo_hi, lo_lo = mag_split(lo_sel)
    return {
        'hi_sel_hi_mag': hi_hi,
        'hi_sel_lo_mag': hi_lo,
        'lo_sel_hi_mag': lo_hi,
        'lo_sel_lo_mag': lo_lo,
    }


def build_groups(stats) -> Dict[str, Dict[str, List[int]]]:
    groups = {}
    for site, st in stats.items():
        groups[site] = equal_count_2x2(st['selectivity'], st['magnitude'])
    return groups
