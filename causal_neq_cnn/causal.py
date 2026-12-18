"""Activation patching (Huang-style) vs zero ablation (Leavitt-style) on CNN maps."""
from __future__ import annotations

from typing import Dict, List

import torch

from models import STAGE_NAMES, CifarResNet18, spatial_energy_idx, take_channels, take_spatial

_SITE_SEED = {name: i + 1 for i, name in enumerate(STAGE_NAMES)}


def logit_diff(logits: torch.Tensor, src_y: int, tgt_y: int) -> float:
    return float(logits[src_y] - logits[tgt_y])


@torch.no_grad()
def _run(model, img, device, intervene=None):
    img = img.unsqueeze(0).to(device) if img.dim() == 3 else img.to(device)
    logits, cache = model.forward_cache(img, intervene=intervene)
    return logits[0].cpu(), {k: v[0].cpu() for k, v in cache.items()}


def aggregate(rows: List[dict]) -> dict:
    n = max(len(rows), 1)
    return {
        'logit_diff': sum(r['patched_logit_diff'] for r in rows) / n,
        'flip': sum(int(r['patched_pred'] == r['src_pred']) for r in rows) / n,
        'changed': sum(int(r['patched_pred'] != r['tgt_pred']) for r in rows) / n,
    }


def _pairs(ys: torch.Tensor, n_pairs: int):
    pairs = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= n_pairs:
                return pairs
    return pairs


def _spatial_spec(kind_high, src_maps, frac, seed=0):
    if kind_high == 'object':
        return spatial_energy_idx(src_maps, frac=frac, high=True)
    if kind_high == 'background':
        return spatial_energy_idx(src_maps, frac=frac, high=False)
    if kind_high == 'random':
        h, w = src_maps.shape[-2:]
        k = max(1, int(round(h * w * frac)))
        g = torch.Generator()
        g.manual_seed(int(seed) % (2**31 - 1))
        return torch.randperm(h * w, generator=g)[:k].tolist()
    raise ValueError(kind_high)


@torch.no_grad()
def run_spatial_patching(model: CifarResNet18, loader, device, n_pairs=40, frac=0.25):
    """Patch object / background / random spatial cells, plus full map and GAP."""
    model.eval()
    imgs, ys = [], []
    for x, y in loader:
        imgs.append(x)
        ys.append(y)
        if sum(t.size(0) for t in imgs) >= n_pairs * 4:
            break
    imgs = torch.cat(imgs)
    ys = torch.cat(ys)
    pairs = _pairs(ys, n_pairs)

    kinds = ['object', 'background', 'random', 'all', 'gap']
    acc = {k: {s: [] for s in (STAGE_NAMES if k != 'gap' else ['gap'])} for k in kinds}

    for i, j in pairs:
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        src_logits, src_cache = _run(model, src_img, device)
        tgt_logits, _ = _run(model, tgt_img, device)
        src_pred, tgt_pred = int(src_logits.argmax()), int(tgt_logits.argmax())

        for site in STAGE_NAMES:
            smap = src_cache[site]
            for kind in ['object', 'background', 'random']:
                idx = _spatial_spec(kind, smap, frac, seed=i * 1009 + j * 17 + _SITE_SEED[site])
                spec = {'kind': 'patch_spatial', 'idx': idx, 'vals': take_spatial(smap, idx)}
                patched, _ = _run(model, tgt_img, device, {'site': site, 'spec': spec})
                acc[kind][site].append({
                    'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': src_pred,
                    'tgt_pred': tgt_pred,
                })
            spec = {'kind': 'patch_all', 'vals': smap}
            patched, _ = _run(model, tgt_img, device, {'site': site, 'spec': spec})
            acc['all'][site].append({
                'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                'patched_pred': int(patched.argmax()),
                'src_pred': src_pred,
                'tgt_pred': tgt_pred,
            })

        spec = {'kind': 'patch', 'vals': src_cache['gap']}
        patched, _ = _run(model, tgt_img, device, {'site': 'gap', 'spec': spec})
        acc['gap']['gap'].append({
            'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
            'patched_pred': int(patched.argmax()),
            'src_pred': src_pred,
            'tgt_pred': tgt_pred,
        })

    summary = {}
    for kind, sites in acc.items():
        summary[kind] = {s: aggregate(rows) for s, rows in sites.items()}
    return summary


@torch.no_grad()
def run_spatial_ablation(model: CifarResNet18, loader, device, n_images=80, frac=0.25):
    """Zero object/background/random spatial / GAP; flip = prediction changed."""
    model.eval()
    imgs, ys = [], []
    for x, y in loader:
        imgs.append(x)
        ys.append(y)
        if sum(t.size(0) for t in imgs) >= n_images:
            break
    imgs = torch.cat(imgs)[:n_images]
    kinds = ['object', 'background', 'random']
    acc = {k: {s: [] for s in STAGE_NAMES} for k in kinds}
    acc['gap'] = {'gap': []}

    for i in range(imgs.size(0)):
        img = imgs[i]
        logits, cache = _run(model, img, device)
        pred = int(logits.argmax())
        for site in STAGE_NAMES:
            maps = cache[site]
            for kind in kinds:
                idx = _spatial_spec(kind, maps, frac, seed=i * 1009 + _SITE_SEED[site])
                spec = {'kind': 'zero_spatial', 'idx': idx}
                patched, _ = _run(model, img, device, {'site': site, 'spec': spec})
                acc[kind][site].append({
                    'patched_logit_diff': float(patched[pred] - logits[pred]),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': pred,
                    'tgt_pred': pred,
                })
        patched, _ = _run(model, img, device, {'site': 'gap', 'spec': {'kind': 'zero'}})
        acc['gap']['gap'].append({
            'patched_logit_diff': float(patched[pred] - logits[pred]),
            'patched_pred': int(patched.argmax()),
            'src_pred': pred,
            'tgt_pred': pred,
        })

    summary = {}
    for kind, sites in acc.items():
        summary[kind] = {}
        for s, rows in sites.items():
            n = max(len(rows), 1)
            summary[kind][s] = {
                'logit_diff': sum(r['patched_logit_diff'] for r in rows) / n,
                'flip': sum(int(r['patched_pred'] != r['tgt_pred']) for r in rows) / n,
                'changed': sum(int(r['patched_pred'] != r['tgt_pred']) for r in rows) / n,
            }
    return summary


@torch.no_grad()
def run_channel_interventions(model, loader, device, groups_by_site, n_pairs=40, n_ablate=80):
    """Patch (src→tgt) and zero ablation for Leavitt channel cells."""
    model.eval()
    imgs, ys = [], []
    for x, y in loader:
        imgs.append(x)
        ys.append(y)
        if sum(t.size(0) for t in imgs) >= max(n_pairs * 4, n_ablate):
            break
    imgs = torch.cat(imgs)
    ys = torch.cat(ys)
    pairs = _pairs(ys, n_pairs)

    patch = {site: {cell: [] for cell in groups_by_site[site]} for site in groups_by_site}
    for i, j in pairs:
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        src_logits, src_cache = _run(model, src_img, device)
        tgt_logits, _ = _run(model, tgt_img, device)
        src_pred = int(src_logits.argmax())
        tgt_pred = int(tgt_logits.argmax())
        for site, cells in groups_by_site.items():
            smap = src_cache[site]
            for cell, idx in cells.items():
                spec = {'kind': 'patch_channels', 'idx': idx, 'vals': take_channels(smap, idx)}
                patched, _ = _run(model, tgt_img, device, {'site': site, 'spec': spec})
                patch[site][cell].append({
                    'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': src_pred,
                    'tgt_pred': tgt_pred,
                })

    ablate = {site: {cell: [] for cell in groups_by_site[site]} for site in groups_by_site}
    for i in range(min(n_ablate, imgs.size(0))):
        img = imgs[i]
        logits, cache = _run(model, img, device)
        pred = int(logits.argmax())
        for site, cells in groups_by_site.items():
            for cell, idx in cells.items():
                spec = {'kind': 'zero_channels', 'idx': idx}
                patched, _ = _run(model, img, device, {'site': site, 'spec': spec})
                ablate[site][cell].append({
                    'patched_logit_diff': float(patched[pred] - logits[pred]),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': pred,
                    'tgt_pred': pred,
                })

    def pack_patch(rows):
        return aggregate(rows)

    def pack_ablate(rows):
        n = max(len(rows), 1)
        return {
            'logit_diff': sum(r['patched_logit_diff'] for r in rows) / n,
            'flip': sum(int(r['patched_pred'] != r['tgt_pred']) for r in rows) / n,
            'changed': sum(int(r['patched_pred'] != r['tgt_pred']) for r in rows) / n,
        }

    return {
        'patch': {s: {c: pack_patch(patch[s][c]) for c in patch[s]} for s in patch},
        'ablate': {s: {c: pack_ablate(ablate[s][c]) for c in ablate[s]} for s in ablate},
    }
