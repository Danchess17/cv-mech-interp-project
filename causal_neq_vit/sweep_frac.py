"""How many spatial tokens must be patched before class identity transfers (ViT).

I_k ranked once on the last block (attn or Chefer), then those indices are
patched at every layer. k=4 is one point; k=N is all patches (not CLS).

  python sweep_frac.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --ik attn
  python sweep_frac.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --ik chefer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from analyze import load_model
from patching import _run, aggregate_flip_and_delta, logit_diff, normalize_ik, seq_idx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for


def ranked_patches(model, img, device, ik):
    """Spatial indices, high score first. Last block."""
    img = img.to(device)
    if ik == 'chefer':
        scores, _ = model.chefer_cls_patch_scores(img, layer=-1)
        flat = scores.reshape(-1)
    else:
        with torch.no_grad():
            flat = model.cls_attention_map(img.unsqueeze(0), layer=-1)[0].reshape(-1)
    return torch.argsort(flat, descending=True).tolist()


def run_sweep(model, loader, device, n_pairs, ks, ik):
    imgs, ys = [], []
    for batch in loader:
        imgs.append(batch[0])
        ys.append(batch[1])
        if sum(t.size(0) for t in imgs) >= n_pairs * 4:
            break
    imgs = torch.cat(imgs)
    ys = torch.cat(ys)
    pairs = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= n_pairs:
                break
        if len(pairs) >= n_pairs:
            break

    n_patch = model.num_patches
    depth = model.depth
    kinds = ['object', 'random']
    acc = {kind: {k: [[] for _ in range(depth)] for k in ks} for kind in kinds}
    g = torch.Generator()

    for pi, (i, j) in enumerate(pairs):
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        src_logits, src_cache = _run(model, src_img, device)
        tgt_logits, _ = _run(model, tgt_img, device)
        src_pred, tgt_pred = int(src_logits.argmax()), int(tgt_logits.argmax())
        ranked = ranked_patches(model, src_img, device, ik)
        g.manual_seed((i * 1009) % (2**31 - 1))
        rnd_all = torch.randperm(n_patch, generator=g).tolist()
        for k in ks:
            kk = min(int(k), n_patch)
            idx_map = {
                'object': seq_idx(ranked[:kk]),
                'random': seq_idx(rnd_all[:kk]),
            }
            for kind, tidx in idx_map.items():
                t = torch.tensor(tidx, dtype=torch.long)
                for layer in range(depth):
                    vals = src_cache[layer][t]
                    patched, _ = _run(
                        model, tgt_img, device,
                        patch_layer=layer, patch_idx=t, patch_vals=vals,
                    )
                    acc[kind][k][layer].append({
                        'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                        'patched_pred': int(patched.argmax()),
                        'src_pred': src_pred,
                    })
        if (pi + 1) % 10 == 0:
            print(f'  pairs {pi + 1}/{len(pairs)}')

    summary = {}
    for kind in kinds:
        summary[kind] = []
        for k in ks:
            per_layer = [aggregate_flip_and_delta(acc[kind][k][L]) for L in range(depth)]
            for L, row in enumerate(per_layer):
                summary[kind].append({
                    'k': int(k),
                    'frac': int(k) / n_patch,
                    'layer': L + 1,
                    **row,
                })
    return summary, n_patch, depth, len(pairs)


def threshold(rows, layer, flip_min=0.5):
    sub = [r for r in rows if r['layer'] == layer]
    sub.sort(key=lambda r: r['k'])
    for r in sub:
        if r['flip'] >= flip_min:
            return r['k'], r['frac']
    return None, None


def plot_sweep(data, out):
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(out, exist_ok=True)
    ik = data['ik']
    n = data['n_patches']
    show = data.get('plot_layers') or [2, 6, 9, 12]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharex=True, sharey=True)
    for ax, L in zip(axes.ravel(), show):
        for kind, ls in [('object', '-'), ('random', '--')]:
            rows = [r for r in data['patch'][kind] if r['layer'] == L]
            rows.sort(key=lambda r: r['k'])
            lab = f'{ik} object' if kind == 'object' else 'random'
            ax.plot([r['k'] for r in rows], [r['flip'] for r in rows],
                    marker='o', ms=3.5, ls=ls, color=color_for(kind), label=lab)
        ax.axhline(0.5, ls=':', c='gray', lw=0.8)
        ax.set_title(f'block {L}')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.set_xlabel(f'k spatial tokens (N={n})')
        ax.set_ylabel('patch flip')
    fig.suptitle(f'ViT patch-flip vs |I_k|  ik={ik}  n_pairs={data["n_pairs"]}', y=1.02)
    fig.tight_layout()
    path = os.path.join(out, f'cifar_{ik}_frac_sweep.png')
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ks = data['ks']
    depth = data['depth']
    for ax, kind in zip(axes, ['object', 'random']):
        mat = np.zeros((depth, len(ks)))
        for r in data['patch'][kind]:
            mat[r['layer'] - 1, ks.index(r['k'])] = r['flip']
        im = ax.imshow(mat, aspect='auto', vmin=0, vmax=1, cmap='magma')
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks, fontsize=7, rotation=45)
        ax.set_yticks(range(depth))
        ax.set_yticklabels(range(1, depth + 1))
        ax.set_xlabel('k')
        ax.set_ylabel('layer')
        ax.set_title(f'{ik} object' if kind == 'object' else 'random')
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f'ViT flip heatmap  ik={ik}', y=1.03)
    fig.tight_layout()
    path = os.path.join(out, f'cifar_{ik}_frac_heatmap.png')
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='')
    p.add_argument('--fig-dir', default='./figures')
    p.add_argument('--n-pairs', type=int, default=40)
    p.add_argument('--fracs', default=','.join(f'{i/20:.2f}' for i in range(1, 21)),
                   help='default 0.05,0.10,…,1.00 → k=round(frac·N)')
    p.add_argument('--ks', default='', help='override explicit k list; empty = from --fracs')
    p.add_argument('--ik', default='attn')
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--patch-size', type=int, default=8)
    args = p.parse_args()
    ik = normalize_ik(args.ik)
    if not args.out:
        args.out = f'./results/cifar_vit_frac_{ik}.json'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.ckpt, 10, args.img_size, args.patch_size, device)
    n = model.num_patches
    if args.ks.strip():
        ks = [int(x) for x in args.ks.split(',') if x.strip()]
    else:
        fracs = [float(x) for x in args.fracs.split(',') if x.strip()]
        ks = sorted({max(1, int(round(f * n))) for f in fracs})
    tf = transforms.Compose([transforms.Resize(args.img_size), transforms.ToTensor()])
    ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=tf)
    loader = DataLoader(Subset(ds, list(range(max(args.n_pairs * 4, 200)))),
                        batch_size=32, shuffle=False)
    print(f'ViT sweep ik={ik} ks={ks} n_pairs={args.n_pairs} device={device}')
    summary, n_patch, depth, n_pairs = run_sweep(model, loader, device, args.n_pairs, ks, ik)
    thr = {
        kind: {str(L): {'k': threshold(summary[kind], L)[0], 'frac': threshold(summary[kind], L)[1]}
               for L in range(1, depth + 1)}
        for kind in summary
    }
    blob = {
        'task': 'cifar',
        'ik': ik,
        'n_pairs': n_pairs,
        'ks': ks,
        'n_patches': n_patch,
        'depth': depth,
        'patch': summary,
        'threshold_flip_ge_0.5': thr,
        'plot_layers': [2, 6, 9, 12],
    }
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(blob, f, indent=2)
    print('wrote', args.out)
    print('min k with flip≥0.5 (object last layer)', thr['object'][str(depth)])
    plot_sweep(blob, args.fig_dir)


if __name__ == '__main__':
    main()
