"""Figures: probe vs site, patch vs ablate, Leavitt 2×2, mismatch."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for

SITES_CONV = ['layer1', 'layer2', 'layer3', 'layer4']
CELLS = ['hi_sel_hi_mag', 'hi_sel_lo_mag', 'lo_sel_hi_mag', 'lo_sel_lo_mag']
CELL_LABELS = ['hi sel\nhi mag', 'hi sel\nlo mag', 'lo sel\nhi mag', 'lo sel\nlo mag']


def _load(path):
    with open(path) as f:
        return json.load(f)


def plot_probes(data, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    names = SITES_CONV + ['gap']
    xmap = {s: i for i, s in enumerate(names)}
    for kind, site_acc in data['probes'].items():
        sites = [s for s in names if s in site_acc]
        xs = [xmap[s] for s in sites]
        ys = [site_acc[s] for s in sites]
        ax.plot(xs, ys, marker='o', color=color_for(kind), label=kind)
    ax.axhline(0.1, ls='--', c='gray', lw=0.8, label='chance')
    ax.set_xticks(range(5))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('linear probe accuracy')
    ax.set_title('Decodability (CIFAR ResNet-18)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cnn_probes.png'), dpi=160)
    plt.close(fig)


def plot_patch_curves(data, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    patch = data['patch']
    xs = np.arange(len(SITES_CONV))
    for kind in ['object', 'background', 'random', 'all']:
        if kind not in patch:
            continue
        ys = [patch[kind][s]['flip'] for s in SITES_CONV]
        ax.plot(xs, ys, marker='o', color=color_for(kind), label=f'patch {kind}')
    gap_flip = patch.get('gap', {}).get('gap', {}).get('flip')
    if gap_flip is not None:
        ax.axhline(gap_flip, ls=':', c=color_for('gap'), label=f'patch GAP ({gap_flip:.2f})')
    ax.set_xticks(xs)
    ax.set_xticklabels(SITES_CONV)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel('P(pred = source)')
    ax.set_title('Activation patching')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cnn_patch.png'), dpi=160)
    plt.close(fig)


def plot_mismatch(data, out):
    """One panel: color = k, ○ probe, □ patch. `all` probe = gap_pool (mean of whole map)."""
    from matplotlib.lines import Line2D
    probes = data['probes']
    patch = data['patch']
    xs = np.arange(len(SITES_CONV))
    kinds = [
        ('object', 'object', 'object'),
        ('background', 'background', 'background'),
        ('random', 'random', 'random'),
        ('all', 'gap_pool', 'all'),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for label, probe_key, patch_key in kinds:
        c = color_for(label)
        acc = [probes.get(probe_key, {}).get(s, np.nan) for s in SITES_CONV]
        flip = [patch.get(patch_key, {}).get(s, {}).get('flip', np.nan) for s in SITES_CONV]
        ax.plot(xs, acc, marker='o', color=c, lw=1.6)
        ax.plot(xs, flip, marker='s', color=c, lw=1.6, ls='--')
    ax.axhline(0.1, ls=':', c='gray', lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(SITES_CONV)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel('probe Acc  /  patch flip')
    ax.set_title('CNN: probe vs patch  (○ probe, □ patch)')
    kind_handles = [Line2D([0], [0], color=color_for(k[0]), marker='o', label=k[0])
                    for k in kinds]
    style_handles = [
        Line2D([0], [0], color='k', marker='o', linestyle='None', label='probe'),
        Line2D([0], [0], color='k', marker='s', linestyle='None', label='patch'),
    ]
    ax.legend(handles=kind_handles + style_handles, ncol=3, fontsize=8, loc='center right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cnn_mismatch.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_ablate_vs_patch(data, out):
    """H4: same spatial units, zero vs transplant."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    xs = np.arange(len(SITES_CONV))
    for ax, kind in zip(axes, ['object', 'background', 'random']):
        c = color_for(kind)
        p = [data['patch'].get(kind, {}).get(s, {}).get('flip', np.nan) for s in SITES_CONV]
        a = [data['ablate'].get(kind, {}).get(s, {}).get('flip', np.nan) for s in SITES_CONV]
        ax.plot(xs, p, marker='s', color=c, label='patch flip (→ source)')
        ax.plot(xs, a, marker='o', color=c, ls='--', label='ablate flip (changed)')
        ax.set_title(kind)
        ax.set_xticks(xs)
        ax.set_xticklabels(SITES_CONV, fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('flip rate')
    fig.suptitle('H4: ablation ≠ activation patching', y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'cnn_ablate_vs_patch.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def _grid(ax, values, title, vmin=0, vmax=1):
    mat = np.array(values, dtype=float).reshape(2, 2)
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap='magma')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['hi mag', 'lo mag'])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['hi sel', 'lo sel'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', color='w', fontsize=9)
    ax.set_title(title, fontsize=9)
    return im


def plot_leavitt(data, out):
    lv = data['leavitt']
    sites = [s for s in SITES_CONV if s in lv['probe']]
    fig, axes = plt.subplots(len(sites), 3, figsize=(8.4, 2.4 * len(sites)))
    if len(sites) == 1:
        axes = np.array([axes])
    order = ['hi_sel_hi_mag', 'hi_sel_lo_mag', 'lo_sel_hi_mag', 'lo_sel_lo_mag']
    im = None
    for r, site in enumerate(sites):
        probe_v = [lv['probe'][site][c] for c in order]
        patch_v = [lv['patch'][site][c]['flip'] for c in order]
        ablate_v = [lv['ablate'][site][c]['flip'] for c in order]
        im = _grid(axes[r, 0], probe_v, f'{site} probe')
        _grid(axes[r, 1], patch_v, f'{site} patch flip')
        _grid(axes[r, 2], ablate_v, f'{site} ablate flip')
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, label='score')
    fig.suptitle('H5: Leavitt grid (selectivity × magnitude)', y=1.01)
    fig.savefig(os.path.join(out, 'cnn_leavitt.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json', required=True)
    p.add_argument('--out', default='./figures')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = _load(args.json)
    plot_probes(data, args.out)
    plot_patch_curves(data, args.out)
    plot_mismatch(data, args.out)
    plot_ablate_vs_patch(data, args.out)
    plot_leavitt(data, args.out)
    print('figures in', args.out)


if __name__ == '__main__':
    main()
