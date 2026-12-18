"""Linear probes on CLIP tokens: cls / object / background / random."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from clip_wrap import ClipZs


def _fit_probe(x_train, y_train, x_test, y_test, n_classes, device, epochs=25, lr=1e-2):
    probe = nn.Linear(x_train.size(1), n_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, y_train),
                        batch_size=min(128, len(x_train)), shuffle=True)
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


@torch.no_grad()
def collect(model: ClipZs, loader, device, kind: str, max_images=2000):
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(model.depth)]
    labels = []
    n = 0
    g = torch.Generator().manual_seed(0)
    for pixel, y, meta in loader:
        pixel = pixel.to(device)
        _, cache, _ = model.forward_cache(pixel)
        b = pixel.size(0)
        for bi in range(b):
            if kind == 'cls':
                idx = [0]
            elif kind == 'object':
                spatial = meta['object'][bi]
                if isinstance(spatial, torch.Tensor):
                    spatial = spatial.tolist()
                if not spatial:
                    continue
                idx = [1 + int(spatial[n % len(spatial)])]
            elif kind == 'background':
                spatial = meta['background'][bi]
                if isinstance(spatial, torch.Tensor):
                    spatial = spatial.tolist()
                if not spatial:
                    continue
                idx = [1 + int(spatial[n % len(spatial)])]
            elif kind == 'random':
                idx = [1 + int(torch.randint(0, model.num_patches, (1,), generator=g))]
            else:
                raise ValueError(kind)
            for layer, tok in enumerate(cache):
                per_layer[layer].append(tok[bi, idx].mean(0).cpu())
            labels.append(int(y[bi]))
            n += 1
            if n >= max_images:
                break
        if n >= max_images:
            break
    ys = torch.tensor(labels, dtype=torch.long)
    feats = [torch.stack(xs) if xs else torch.zeros(0, model.dim) for xs in per_layer]
    return feats, ys


def probe_all(model, train_loader, test_loader, device, kinds=None):
    kinds = kinds or ['cls', 'object', 'background', 'random']
    out: Dict[str, List[float]] = {}
    for kind in kinds:
        print(f'  probe {kind}')
        tr, ytr = collect(model, train_loader, device, kind, max_images=2000)
        te, yte = collect(model, test_loader, device, kind, max_images=800)
        accs = []
        for layer in tqdm(range(model.depth), desc=kind, leave=False):
            accs.append(_fit_probe(tr[layer], ytr, te[layer], yte, 10, device))
        out[kind] = accs
        print('   ', [round(a, 3) for a in accs])
    return out
