"""Linear probes on GAP / spatial pools / channel groups."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models import STAGE_NAMES, CifarResNet18, spatial_energy_idx


def _fit_probe(x_train, y_train, x_test, y_test, n_classes, device, epochs=30, lr=1e-2):
    probe = nn.Linear(x_train.size(1), n_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, y_train),
                        batch_size=min(256, len(x_train)), shuffle=True)
    for _ in range(epochs):
        probe.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(probe(xb), yb).backward()
            opt.step()
    probe.eval()
    with torch.no_grad():
        pred = probe(x_test.to(device)).argmax(1).cpu()
    return float((pred == y_test).float().mean())


def _spatial_vec(maps: torch.Tensor, idx: List[int]) -> torch.Tensor:
    c, h, w = maps.shape
    return maps.view(c, h * w)[:, idx].mean(1)


@torch.no_grad()
def collect_site_features(model: CifarResNet18, loader, device, kind: str,
                          frac=0.25, max_images=4000):
    """
    kind: gap | object | background | random | gap_pool
      gap       — only defined at site 'gap' (vector)
      gap_pool  — spatial mean of the whole map (GAP analogue at each conv stage)
      object    — mean over top-energy spatial cells
      background— mean over bottom-energy cells
      random    — mean over a random subset of the same size
    Returns dict site -> [N, D], labels [N]
    """
    model.eval()
    buckets = {s: [] for s in (STAGE_NAMES + ['gap'])}
    labels = []
    n = 0
    g = torch.Generator(device='cpu')
    g.manual_seed(0)
    for imgs, y in loader:
        imgs = imgs.to(device)
        _, cache = model.forward_cache(imgs)
        b = imgs.size(0)
        for bi in range(b):
            labels.append(int(y[bi]))
            for site in STAGE_NAMES:
                maps = cache[site][bi]
                if kind == 'gap_pool':
                    vec = maps.mean(dim=(1, 2))
                elif kind == 'object':
                    idx = spatial_energy_idx(maps, frac=frac, high=True)
                    vec = _spatial_vec(maps, idx)
                elif kind == 'background':
                    idx = spatial_energy_idx(maps, frac=frac, high=False)
                    vec = _spatial_vec(maps, idx)
                elif kind == 'random':
                    c, h, w = maps.shape
                    k = max(1, int(round(h * w * frac)))
                    idx = torch.randperm(h * w, generator=g)[:k].tolist()
                    vec = _spatial_vec(maps, idx)
                else:
                    raise ValueError(kind)
                buckets[site].append(vec.cpu())
            if kind == 'gap_pool':
                buckets['gap'].append(cache['gap'][bi].cpu())
            n += 1
            if n >= max_images:
                break
        if n >= max_images:
            break
    ys = torch.tensor(labels, dtype=torch.long)
    feats = {s: torch.stack(v) if v else torch.zeros(0, 1) for s, v in buckets.items()}
    return feats, ys


def probe_spatial_sites(model, train_loader, test_loader, device, n_classes=10,
                        kinds=None, frac=0.25):
    kinds = kinds or ['gap_pool', 'object', 'background', 'random']
    out: Dict[str, Dict[str, List[float]]] = {}
    for kind in kinds:
        print(f'  probe {kind}')
        tr, ytr = collect_site_features(model, train_loader, device, kind, frac=frac, max_images=4000)
        te, yte = collect_site_features(model, test_loader, device, kind, frac=frac, max_images=1000)
        site_accs = {}
        sites = STAGE_NAMES + (['gap'] if kind == 'gap_pool' else [])
        for site in tqdm(sites, desc=kind, leave=False):
            if tr[site].size(0) < 8:
                site_accs[site] = float('nan')
                continue
            site_accs[site] = _fit_probe(tr[site], ytr, te[site], yte, n_classes, device)
        print('   ', {k: round(v, 3) for k, v in site_accs.items()})
        out[kind] = site_accs
    return out


def probe_channel_groups(model, train_loader, test_loader, device, groups_by_site,
                         n_classes=10, max_train=4000, max_test=1000):
    """
    groups_by_site[site][cell_name] = list of channel indices.
    Feature = spatial mean of those channels.
    """
    @torch.no_grad()
    def collect(loader, limit):
        xs = {site: {cell: [] for cell in groups_by_site[site]} for site in groups_by_site}
        ys = []
        n = 0
        for imgs, y in loader:
            imgs = imgs.to(device)
            _, cache = model.forward_cache(imgs)
            for bi in range(imgs.size(0)):
                ys.append(int(y[bi]))
                for site, cells in groups_by_site.items():
                    maps = cache[site][bi]
                    pooled = maps.mean(dim=(1, 2))
                    for cell, idx in cells.items():
                        xs[site][cell].append(pooled[idx].cpu())
                n += 1
                if n >= limit:
                    break
            if n >= limit:
                break
        return xs, torch.tensor(ys, dtype=torch.long)

    print('  probe leavitt channel groups')
    tr, ytr = collect(train_loader, max_train)
    te, yte = collect(test_loader, max_test)
    acc = {}
    for site in groups_by_site:
        acc[site] = {}
        for cell in groups_by_site[site]:
            xtr = torch.stack(tr[site][cell])
            xte = torch.stack(te[site][cell])
            acc[site][cell] = _fit_probe(xtr, ytr, xte, yte, n_classes, device)
        print('   ', site, {k: round(v, 3) for k, v in acc[site].items()})
    return acc
