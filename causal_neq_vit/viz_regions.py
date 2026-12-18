"""Overlay object / background / random patches on a CIFAR image (TinyViT).

Same I_k as analyze/asr: --ik attn | chefer.

  python viz_regions.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --index 12 --ik attn
  python viz_regions.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --index 12 --ik chefer
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from torchvision import datasets, transforms

from analyze import load_model
from patching import cifar_object_background_idx, normalize_ik

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for

CIFAR_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]
COLORS = {k: color_for(k) for k in ('object', 'background', 'random')}


def to_np(img):
    return img.detach().cpu().permute(1, 2, 0).numpy()


def upsample(img_hwc, scale):
    return np.repeat(np.repeat(img_hwc, scale, axis=0), scale, axis=1)


def cell_rc(idx, grid):
    return divmod(int(idx), grid)


def draw_cells(ax, indices, grid, pix, color, alpha=0.4, lw=2.0):
    cell = pix // grid
    for i in indices:
        r, c = cell_rc(i, grid)
        ax.add_patch(plt.Rectangle(
            (c * cell, r * cell), cell, cell,
            facecolor=color, edgecolor=color, alpha=alpha, linewidth=lw,
        ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--index', type=int, default=12, help='CIFAR-10 test index')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--patch-size', type=int, default=8)
    p.add_argument('--scale', type=int, default=4, help='upsample for display')
    p.add_argument('--ik', default='attn', help='attn (CLS attention) or chefer (GAE)')
    p.add_argument('--out', default='',
                   help='default: ./figures/vit_regions_{ik}.png')
    args = p.parse_args()
    ik = normalize_ik(args.ik)
    if not args.out:
        args.out = f'./figures/vit_regions_{ik}.png'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    grid = args.img_size // args.patch_size
    pix = args.img_size * args.scale

    tf = transforms.Compose([transforms.Resize(args.img_size), transforms.ToTensor()])
    ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=tf)
    img, y = ds[args.index]
    model = load_model(args.ckpt, 10, args.img_size, args.patch_size, device)
    with torch.no_grad():
        pred = int(model(img.unsqueeze(0).to(device)).argmax(1))
    obj, bg = cifar_object_background_idx(model, img, device, k=args.k, ik=ik)
    used = set(obj) | set(bg)
    rest = [i for i in range(grid * grid) if i not in used]
    g = torch.Generator().manual_seed(args.index)
    perm = torch.randperm(len(rest), generator=g).tolist()
    rnd = [rest[i] for i in perm[: min(args.k, len(rest))]]

    vis = upsample(to_np(img), args.scale)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    ax = axes[0]
    ax.imshow(vis, interpolation='nearest')
    ax.set_title(f'input  y={CIFAR_NAMES[y]}  pred={CIFAR_NAMES[pred]}')
    ax.axis('off')
    # light grid
    cell = pix // grid
    for i in range(1, grid):
        ax.axhline(i * cell, color='white', lw=0.4, alpha=0.5)
        ax.axvline(i * cell, color='white', lw=0.4, alpha=0.5)

    ax = axes[1]
    ax.imshow(vis, interpolation='nearest')
    draw_cells(ax, bg, grid, pix, COLORS['background'], alpha=0.35)
    draw_cells(ax, rnd, grid, pix, COLORS['random'], alpha=0.45)
    draw_cells(ax, obj, grid, pix, COLORS['object'], alpha=0.45)
    ax.set_title(f'I_k on {grid}×{grid} patches  (k={args.k})')
    ax.axis('off')
    handles = [mpatches.Patch(color=COLORS[n], label=n, alpha=0.6) for n in COLORS]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f'TinyViT I_k={ik}: object = top-k, background = bottom-k, random = other cells',
                 fontsize=10, y=1.02)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(args.out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', args.out)
    print('object patches', obj)
    print('background', bg)
    print('random', rnd)


if __name__ == '__main__':
    main()
