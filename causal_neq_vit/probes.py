"""Linear probes: can count/class be decoded from a token type at each layer?"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def _fit_probe(x_train, y_train, x_test, y_test, n_classes, device, epochs=40, lr=1e-2):
    probe = nn.Linear(x_train.size(1), n_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    ds = TensorDataset(x_train, y_train)
    loader = DataLoader(ds, batch_size=min(256, len(ds)), shuffle=True)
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
def collect_token_features(model, loader, device, kind: str, max_batches=None):
    """
    kind: 'cls' | 'object' | 'background' | 'random'
    For CIFAR, object/background/random come from meta (attn or Chefer I_k).
    """
    model.eval()
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(model.depth)]
    labels: List[torch.Tensor] = []
    n = 0
    for batch in loader:
        imgs, y = batch[0].to(device), batch[1]
        metas = batch[2] if len(batch) > 2 else None
        _, cache, _ = model.forward_cache(imgs)
        b = imgs.size(0)
        for bi in range(b):
            if kind == 'cls':
                idx = [0]
            elif kind == 'object':
                spatial = metas[bi]['object_patches']
                if not spatial:
                    continue
                idx = [1 + int(spatial[n % len(spatial)])]
            elif kind == 'background':
                spatial = metas[bi]['background_patches']
                if not spatial:
                    continue
                idx = [1 + int(spatial[n % len(spatial)])]
            elif kind == 'random':
                spatial = metas[bi]['random_patches']
                if not spatial:
                    continue
                idx = [1 + int(p) for p in spatial]
            else:
                raise ValueError(kind)
            for layer, tok in enumerate(cache):
                per_layer[layer].append(tok[bi, idx].mean(0).cpu())
            labels.append(int(y[bi]))
            n += 1
        if max_batches is not None and n >= max_batches:
            break
    ys = torch.tensor(labels, dtype=torch.long)
    feats = [torch.stack(xs) if xs else torch.zeros(0, model.dim) for xs in per_layer]
    return feats, ys


def probe_all_layers(model, train_loader, test_loader, device, n_classes, kinds=None):
    kinds = kinds or ['cls', 'object', 'background']
    results: Dict[str, List[float]] = {}
    for kind in kinds:
        print(f'  probe {kind}')
        tr_x, tr_y = collect_token_features(model, train_loader, device, kind)
        te_x, te_y = collect_token_features(model, test_loader, device, kind)
        accs = []
        for layer in tqdm(range(model.depth), desc=kind, leave=False):
            if tr_x[layer].size(0) < 8:
                accs.append(float('nan'))
                continue
            accs.append(_fit_probe(tr_x[layer], tr_y, te_x[layer], te_y, n_classes, device))
        results[kind] = accs
        print('   ', [round(a, 3) for a in accs])
    return results
