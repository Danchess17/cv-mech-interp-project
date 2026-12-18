"""How large a spatial patch must be before class identity transfers.

Fixed 25% can look 'robust' just because k is small. Sweep frac of cells
(energy or Grad-CAM top-k) → patch flip. `all` at frac=1 is the sanity.

  python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
  python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --map cam
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from analyze import load_model
from causal import _pairs, _run, aggregate, logit_diff
from models import STAGE_NAMES, gradcam_idx, spatial_energy_idx, take_spatial

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for


def _idx(model, img, smap, site, src_pred, device, frac, kind, seed):
    h, w = smap.shape[-2:]
    k = max(1, int(round(h * w * frac)))
    if kind == 'random':
        g = torch.Generator()
        g.manual_seed(int(seed) % (2**31 - 1))
        return torch.randperm(h * w, generator=g)[:k].tolist(), k
    if kind == 'object' and frac >= 1.0 - 1e-9:
        return list(range(h * w)), h * w
    if kind == 'cam':
        return gradcam_idx(model, img, site, src_pred, device, frac=frac, high=True), k
    return spatial_energy_idx(smap, frac=frac, high=True), k


def run_sweep(model, loader, device, n_pairs, fracs, maps):
    imgs, ys = [], []
    for x, y in loader:
        imgs.append(x)
        ys.append(y)
        if sum(t.size(0) for t in imgs) >= n_pairs * 4:
            break
    imgs = torch.cat(imgs)
    ys = torch.cat(ys)
    pairs = _pairs(ys, n_pairs)
    kinds = []
    if 'energy' in maps:
        kinds.append('object')
    if 'cam' in maps:
        kinds.append('cam')
    kinds.append('random')

    acc = {kind: {s: {f: [] for f in fracs} for s in STAGE_NAMES} for kind in kinds}
    cells = {s: None for s in STAGE_NAMES}

    for pi, (i, j) in enumerate(pairs):
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        src_logits, src_cache = _run(model, src_img, device)
        tgt_logits, _ = _run(model, tgt_img, device)
        src_pred, tgt_pred = int(src_logits.argmax()), int(tgt_logits.argmax())
        for site in STAGE_NAMES:
            smap = src_cache[site]
            h, w = smap.shape[-2:]
            cells[site] = h * w
            for frac in fracs:
                for kind in kinds:
                    idx, k = _idx(
                        model, src_img, smap, site, src_pred, device, frac, kind,
                        seed=i * 1009 + j * 17 + STAGE_NAMES.index(site) + int(frac * 1000),
                    )
                    spec = {'kind': 'patch_spatial', 'idx': idx, 'vals': take_spatial(smap, idx)}
                    patched, _ = _run(model, tgt_img, device, {'site': site, 'spec': spec})
                    acc[kind][site][frac].append({
                        'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                        'patched_pred': int(patched.argmax()),
                        'src_pred': src_pred,
                        'tgt_pred': tgt_pred,
                        'k': k,
                    })
        if (pi + 1) % 10 == 0:
            print(f'  pairs {pi + 1}/{len(pairs)}')

    summary = {}
    for kind in kinds:
        summary[kind] = {}
        for site in STAGE_NAMES:
            rows = []
            for frac in fracs:
                agg = aggregate(acc[kind][site][frac])
                k = acc[kind][site][frac][0]['k'] if acc[kind][site][frac] else 0
                rows.append({'frac': frac, 'k': k, 'n_cells': cells[site], **agg})
            summary[kind][site] = rows
    return summary, cells, len(pairs)


def threshold(rows, flip_min=0.5):
    for r in rows:
        if r['flip'] >= flip_min:
            return r['frac'], r['k']
    return None, None


def plot_sweep(data, out):
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=True, sharey=True)
    maps = data['maps']
    for ax, site in zip(axes.ravel(), STAGE_NAMES):
        for kind, ls in [('object', '-'), ('cam', '-'), ('random', '--')]:
            if kind not in data['patch']:
                continue
            rows = data['patch'][kind][site]
            xs = [r['frac'] for r in rows]
            ys = [r['flip'] for r in rows]
            label = {'object': 'energy object', 'cam': 'Grad-CAM object', 'random': 'random'}[kind]
            col = {'object': color_for('object'), 'cam': color_for('background'),
                   'random': color_for('random')}[kind]
            ax.plot(xs, ys, marker='o', ms=3.5, ls=ls, color=col, label=label)
        ax.axhline(0.5, ls=':', c='gray', lw=0.8)
        ax.set_title(f'{site}  ({data["n_cells"][site]} cells)')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)
        ax.set_xlabel('frac of spatial cells')
        ax.set_ylabel('patch flip')
    fig.suptitle(f'CNN patch-flip vs |I_k|  (n_pairs={data["n_pairs"]}, maps={maps})', y=1.02)
    fig.tight_layout()
    tag = '_'.join(maps)
    path = os.path.join(out, f'cnn_frac_sweep_{tag}.png')
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='',
                   help='default: ./results/cifar_resnet_frac_{maps}.json')
    p.add_argument('--fig-dir', default='./figures')
    p.add_argument('--n-pairs', type=int, default=40)
    p.add_argument('--fracs', default=','.join(f'{i/20:.2f}' for i in range(1, 21)),
                   help='default 0.05,0.10,…,1.00')
    p.add_argument('--map', default='energy', help='energy, cam, or energy,cam')
    args = p.parse_args()
    maps = [m.strip() for m in args.map.split(',') if m.strip()]
    for m in maps:
        if m not in ('energy', 'cam'):
            raise ValueError(args.map)
    fracs = [float(x) for x in args.fracs.split(',') if x.strip()]
    tag = '_'.join(maps)
    if not args.out:
        args.out = f'./results/cifar_resnet_frac_{tag}.json'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, acc = load_model(args.ckpt, device)
    loader = DataLoader(
        datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=transforms.ToTensor()),
        batch_size=64, shuffle=False,
    )
    print(f'sweep maps={maps} fracs={fracs} n_pairs={args.n_pairs} device={device}')
    summary, cells, n_pairs = run_sweep(model, loader, device, args.n_pairs, fracs, maps)
    blob = {
        'acc': acc,
        'n_pairs': n_pairs,
        'fracs': fracs,
        'maps': maps,
        'n_cells': cells,
        'patch': summary,
        'threshold_flip_ge_0.5': {
            kind: {s: {'frac': threshold(summary[kind][s])[0], 'k': threshold(summary[kind][s])[1]}
                   for s in STAGE_NAMES}
            for kind in summary
        },
    }
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(blob, f, indent=2)
    print('wrote', args.out)
    print('min frac with flip≥0.5', json.dumps(blob['threshold_flip_ge_0.5'], indent=2))
    plot_sweep(blob, args.fig_dir)


if __name__ == '__main__':
    main()
