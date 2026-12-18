"""CLIP figures: probes, causal curves, mismatch, attribution bars."""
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


def _load(path):
    with open(path) as f:
        return json.load(f)


def plot_probes(data, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    layers = np.arange(1, data['depth'] + 1)
    for kind, accs in data['probes'].items():
        ax.plot(layers, accs, marker='o', color=color_for(kind), label=kind)
    ax.axhline(0.1, ls='--', c='gray', lw=0.8, label='chance')
    ax.set_xlabel('layer')
    ax.set_ylabel('linear probe accuracy')
    ax.set_title('Decodability (CLIP ViT-B/32 zero-shot CIFAR)')
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'clip_probes.png'), dpi=160)
    plt.close(fig)


def plot_causal(data, out):
    causal = data['causal']
    layers = np.arange(1, data['depth'] + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for kind in ['cls', 'object', 'background', 'random', 'all']:
        if kind not in causal:
            continue
        ax.plot(layers, [p['flip'] for p in causal[kind]], marker='o',
                color=color_for(kind), label=kind)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('layer')
    ax.set_ylabel('P(pred = source)')
    ax.set_title('Activation patching (CLIP)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'clip_causal.png'), dpi=160)
    plt.close(fig)


def plot_mismatch(data, out):
    """One panel: color = k, ○ probe, □ patch. `all` has patch only (no probe)."""
    from matplotlib.lines import Line2D
    probes = data['probes']
    causal = data['causal']
    layers = np.arange(1, data['depth'] + 1)
    kinds = ['cls', 'object', 'background', 'random', 'all']
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    drawn = []
    for kind in kinds:
        c = color_for(kind)
        has = False
        if kind in probes:
            ax.plot(layers, probes[kind], marker='o', color=c, lw=1.6)
            has = True
        if kind in causal:
            ax.plot(layers, [p['flip'] for p in causal[kind]], marker='s', color=c, lw=1.6, ls='--')
            has = True
        if has:
            drawn.append(kind)
    ax.axhline(0.1, ls=':', c='gray', lw=0.8)
    ax.set_xlabel('layer')
    ax.set_ylabel('probe Acc  /  patch flip')
    ax.set_ylim(-0.05, 1.05)
    ax.set_title('CLIP: probe vs patch  (○ probe, □ patch)')
    kind_handles = [Line2D([0], [0], color=color_for(k), marker='o', label=k)
                    for k in drawn]
    style_handles = [
        Line2D([0], [0], color='k', marker='o', linestyle='None', label='probe'),
        Line2D([0], [0], color='k', marker='s', linestyle='None', label='patch'),
    ]
    ax.legend(handles=kind_handles + style_handles, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'clip_mismatch.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_attr(data, out):
    attr = data.get('attribution_abs') or {}
    if not attr:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    names = list(attr)
    ax.bar(names, [attr[n] for n in names], color=[color_for(n) for n in names])
    ax.set_ylabel('|Act×Grad| (last layer)')
    ax.set_title('Attribution vs token type')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'clip_attribution.png'), dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json', required=True)
    p.add_argument('--out', default='./figures')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = _load(args.json)
    plot_probes(data, args.out)
    plot_causal(data, args.out)
    plot_mismatch(data, args.out)
    plot_attr(data, args.out)
    print('figures in', args.out)


if __name__ == '__main__':
    main()
