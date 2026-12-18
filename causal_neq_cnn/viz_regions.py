"""Overlay object / background / random cells on a CIFAR image (ResNet-18).

Same I_k as analyze/asr, per stage: object = top-25% |activation| energy,
background = bottom-25%, random = disjoint leftover cells (readable figure).

  python viz_regions.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --index 12
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from torchvision import datasets, transforms

from models import STAGE_NAMES, CifarResNet18, spatial_energy_idx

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


def cell_rc(idx, gw):
    return divmod(int(idx), gw)


def draw_cells(ax, indices, gh, gw, pix, color, alpha=0.4, lw=1.5):
    ch, cw = pix / gh, pix / gw
    for i in indices:
        r, c = cell_rc(i, gw)
        ax.add_patch(plt.Rectangle(
            (c * cw, r * ch), cw, ch,
            facecolor=color, edgecolor=color, alpha=alpha, linewidth=lw,
        ))


def load_model(ckpt, device):
    model = CifarResNet18(10)
    blob = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    model.to(device).eval()
    print('loaded', ckpt, 'acc', blob.get('acc') if isinstance(blob, dict) else None)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--index', type=int, default=12)
    p.add_argument('--frac', type=float, default=0.25)
    p.add_argument('--scale', type=int, default=8)
    p.add_argument('--out', default='./figures/cnn_regions.png')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pix = 32 * args.scale

    ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=transforms.ToTensor())
    img, y = ds[args.index]
    model = load_model(args.ckpt, device)
    with torch.no_grad():
        pred = int(model(img.unsqueeze(0).to(device)).argmax(1))
        _, cache = model.forward_cache(img.unsqueeze(0).to(device))

    vis = upsample(to_np(img), args.scale)
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.4))
    axes[0].imshow(vis, interpolation='nearest')
    axes[0].set_title(f'input\ny={CIFAR_NAMES[y]}\npred={CIFAR_NAMES[pred]}')
    axes[0].axis('off')

    g = torch.Generator().manual_seed(args.index)
    for ax, site in zip(axes[1:], STAGE_NAMES):
        maps = cache[site][0].cpu()
        _, h, w = maps.shape
        obj = spatial_energy_idx(maps, frac=args.frac, high=True)
        bg = spatial_energy_idx(maps, frac=args.frac, high=False)
        used = set(obj) | set(bg)
        rest = [i for i in range(h * w) if i not in used]
        k = max(1, int(round(h * w * args.frac)))
        perm = torch.randperm(len(rest), generator=g).tolist() if rest else []
        rnd = [rest[i] for i in perm[: min(k, len(rest))]]
        ax.imshow(vis, interpolation='nearest')
        draw_cells(ax, bg, h, w, pix, COLORS['background'], alpha=0.28)
        draw_cells(ax, rnd, h, w, pix, COLORS['random'], alpha=0.35)
        draw_cells(ax, obj, h, w, pix, COLORS['object'], alpha=0.4)
        ax.set_title(f'{site}\n{h}×{w} cells')
        ax.axis('off')
        print(site, 'object', obj[:8], '... n=', len(obj), 'bg', len(bg), 'rnd', len(rnd))

    handles = [mpatches.Patch(color=COLORS[n], label=n, alpha=0.6) for n in COLORS]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('ResNet-18: object = top-25% |activation|, background = bottom-25%, random = other cells',
                 fontsize=10, y=1.04)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(args.out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
