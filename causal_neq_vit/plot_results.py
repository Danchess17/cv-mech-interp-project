"""Figures: probe vs layer, causal flip vs layer, heatmap, overlay (the paper's core plot)."""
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


COUNTING_CAUSAL_TITLES = {
    'objB_clean_into_corrupt': 'exp1: extra object B → corrupt',
    'emptyB_corrupt_into_clean': 'exp2: empty B → clean',
    'objA_clean_into_corrupt': 'exp3: object A (clean) → corrupt',
    'objA_corrupt_into_clean': 'exp4: object A (corrupt) → clean',
    'cls_clean_into_corrupt': 'exp5: CLS clean → corrupt',
    'cls_corrupt_into_clean': 'exp6: CLS corrupt → clean',
}


def _load(path):
    with open(path) as f:
        return json.load(f)


def _stem(data):
    """counting_mismatch.png vs cifar_attn_mismatch.png / cifar_chefer_mismatch.png."""
    task = data['task']
    ik = data.get('ik')
    if task != 'cifar' or not ik:
        return task
    return f'{task}_{ik}'


def plot_probes(data, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    layers = np.arange(1, data['depth'] + 1)
    for kind, accs in data['probes'].items():
        ax.plot(layers, accs, marker='o', color=color_for(kind), label=kind)
    chance = 1.0 / (8 if data['task'] == 'counting' else 10)
    if data['task'] == 'counting':
        # max_count not stored; chance ~ 1/n_classes unknown. skip or 1/8 default
        pass
    ax.axhline(1.0 / (8 if data['task'] == 'counting' else 10), ls='--', c='gray', lw=0.8, label='chance')
    ax.set_xlabel('layer')
    ax.set_ylabel('linear probe accuracy')
    ax.set_title(f'Decodability ({data["task"]})')
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{_stem(data)}_probes.png'), dpi=160)
    plt.close(fig)


def plot_causal_curves(data, out):
    causal = data['causal']
    n = len(causal)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.2 * rows), squeeze=False)
    layers = np.arange(1, data['depth'] + 1)
    for ax, (name, series) in zip(axes.ravel(), causal.items()):
        flips = [p['flip'] for p in series]
        ax.plot(layers, flips, marker='o', color='C1')
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(COUNTING_CAUSAL_TITLES.get(name, name), fontsize=9)
        ax.set_xlabel('layer')
        ax.set_ylabel('P(pred = source)')
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    fig.suptitle(f'Activation patching ({data["task"]})', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{_stem(data)}_causal.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_heatmap(data, out):
    names = list(data['causal'])
    mat = np.array([[p['flip'] for p in data['causal'][n]] for n in names])
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(names) + 1.8))
    im = ax.imshow(mat, aspect='auto', vmin=0, vmax=1, cmap='magma')
    ax.set_xticks(range(data['depth']))
    ax.set_xticklabels(range(1, data['depth'] + 1))
    labels = [COUNTING_CAUSAL_TITLES.get(n, n) for n in names]
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel('layer')
    fig.colorbar(im, ax=ax, label='flip rate')
    ax.set_title(f'layer × token-type causal effect ({data["task"]})')
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{_stem(data)}_heatmap.png'), dpi=160)
    plt.close(fig)


def plot_mismatch(data, out):
    """One panel: color = k, ○ probe, □ patch."""
    from matplotlib.lines import Line2D
    probes = data['probes']
    layers = np.arange(1, data['depth'] + 1)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    if data['task'] == 'counting':
        pairs = [
            ('object', probes.get('object'), [p['flip'] for p in data['causal']['objA_clean_into_corrupt']]),
            ('CLS', probes.get('cls'), [p['flip'] for p in data['causal']['cls_clean_into_corrupt']]),
        ]
    else:
        pairs = []
        for kind in ['cls', 'object', 'background', 'random']:
            if kind not in probes and kind not in data['causal']:
                continue
            acc = probes.get(kind)
            series = data['causal'].get(kind)
            flip = [p['flip'] for p in series] if series else None
            pairs.append((kind, acc, flip))
    for label, acc, flip in pairs:
        c = color_for(label)
        if acc is not None:
            ax.plot(layers, acc, marker='o', color=c, lw=1.6)
        if flip is not None:
            ax.plot(layers, flip, marker='s', color=c, lw=1.6, ls='--')
    ax.axhline(1.0 / (8 if data['task'] == 'counting' else 10), ls=':', c='gray', lw=0.8)
    ax.set_xlabel('layer')
    ax.set_ylabel('probe Acc  /  patch flip')
    ax.set_ylim(-0.05, 1.05)
    tag = data.get('ik')
    title = f'{data["task"]}: probe vs patch  (○ probe, □ patch)'
    if tag:
        title = f'{data["task"]} I_k={tag}: probe vs patch  (○ probe, □ patch)'
    ax.set_title(title)
    kind_handles = [Line2D([0], [0], color=color_for(k[0]), marker='o', label=k[0])
                    for k in pairs]
    style_handles = [
        Line2D([0], [0], color='k', marker='o', linestyle='None', label='probe'),
        Line2D([0], [0], color='k', marker='s', linestyle='None', label='patch'),
    ]
    ax.legend(handles=kind_handles + style_handles, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'{_stem(data)}_mismatch.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json', required=True)
    p.add_argument('--out', default='./figures')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = _load(args.json)
    plot_probes(data, args.out)
    plot_causal_curves(data, args.out)
    plot_heatmap(data, args.out)
    plot_mismatch(data, args.out)
    print('figures in', args.out)


if __name__ == '__main__':
    main()
