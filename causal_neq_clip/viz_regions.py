"""Object / background / random patches on a CLIP 7×7 grid (CLS attention)."""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from torchvision import datasets

from clip_wrap import CIFAR10_NAMES, load_clip_zs
from patching import object_background_idx

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for

COLORS = {k: color_for(k) for k in ('object', 'background', 'random')}


def draw_cells(ax, indices, grid, pix, color, alpha=0.4):
    cell = pix // grid
    for i in indices:
        r, c = divmod(int(i), grid)
        ax.add_patch(plt.Rectangle(
            (c * cell, r * cell), cell, cell,
            facecolor=color, edgecolor=color, alpha=alpha, linewidth=2,
        ))


def arrow_to(ax, indices, grid, pix, text, color, xytext):
    if not indices:
        return
    cell = pix // grid
    xs, ys = [], []
    for i in indices:
        r, c = divmod(int(i), grid)
        xs.append((c + 0.5) * cell)
        ys.append((r + 0.5) * cell)
    ax.annotate(
        text, xy=(float(np.mean(xs)), float(np.mean(ys))),
        xytext=xytext, textcoords='offset points',
        color=color, fontsize=12, fontweight='bold',
        arrowprops=dict(arrowstyle='-|>', color=color, lw=2),
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=color, alpha=0.9),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--index', type=int, default=12)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--out', default='./figures/clip_regions.png')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, image_tf = load_clip_zs(device)
    raw = datasets.CIFAR10(args.cifar_dir, train=False, download=True)
    pil, y = raw[args.index]
    pil = pil.convert('RGB').resize((224, 224))
    pixel = image_tf(pil)
    with torch.no_grad():
        pred = int(model(pixel.unsqueeze(0).to(device)).argmax(1))
    obj, bg = object_background_idx(model, pixel, device, k=args.k)
    used = set(obj) | set(bg)
    rest = [i for i in range(model.num_patches) if i not in used]
    g = torch.Generator().manual_seed(args.index)
    perm = torch.randperm(len(rest), generator=g).tolist()
    rnd = [rest[i] for i in perm[: args.k]]
    vis = np.array(pil)
    pix = 224
    grid = model.grid
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.4))
    axes[0].imshow(vis)
    axes[0].set_title(f'CLIP input  y={CIFAR10_NAMES[y]}  zs={CIFAR10_NAMES[pred]}')
    axes[0].axis('off')
    ax = axes[1]
    ax.imshow(vis)
    draw_cells(ax, bg, grid, pix, COLORS['background'])
    draw_cells(ax, rnd, grid, pix, COLORS['random'])
    draw_cells(ax, obj, grid, pix, COLORS['object'])
    arrow_to(ax, obj, grid, pix, 'object', COLORS['object'], (-70, -50))
    arrow_to(ax, bg, grid, pix, 'background', COLORS['background'], (40, -50))
    arrow_to(ax, rnd, grid, pix, 'random', COLORS['random'], (40, 45))
    ax.set_title(f'7×7 patches  k={args.k}  (CLS attention)')
    ax.axis('off')
    handles = [mpatches.Patch(color=COLORS[n], label=n, alpha=0.6) for n in COLORS]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('CLIP: object = top-k CLS attention (not Grad-CAM, not the probe)', fontsize=10, y=1.02)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', args.out, 'obj', obj, 'bg', bg, 'rnd', rnd)


if __name__ == '__main__':
    main()
