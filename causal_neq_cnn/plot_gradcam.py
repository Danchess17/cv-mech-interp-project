"""Grad-CAM mismatch: same layout as cnn_mismatch (color = k, ○ probe, □ patch)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kind_colors import color_for

SITES = ['layer1', 'layer2', 'layer3', 'layer4']


def _load(path):
    with open(path) as f:
        return json.load(f)


def _probe_list(d, sites):
    if not d:
        return [np.nan] * len(sites)
    return [d.get(s, np.nan) for s in sites]


def _flip_list(patch_kind, sites):
    if not patch_kind:
        return [np.nan] * len(sites)
    return [patch_kind.get(s, {}).get('flip', np.nan) for s in sites]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json', default='./results/cifar_resnet_gradcam.json')
    p.add_argument('--analysis-json', default='./results/cifar_resnet_analysis.json',
                   help='energy/random/all probes+all patch from the main CNN run')
    p.add_argument('--out', default='./figures')
    args = p.parse_args()
    cam = _load(args.json)
    ana = _load(args.analysis_json) if os.path.exists(args.analysis_json) else {}
    os.makedirs(args.out, exist_ok=True)
    xs = np.arange(len(SITES))
    series = [
        ('CAM object', _probe_list(cam.get('probe_cam_object'), SITES),
         _flip_list(cam['patch'].get('cam_object'), SITES)),
        ('CAM bg', _probe_list(cam.get('probe_cam_background'), SITES),
         _flip_list(cam['patch'].get('cam_background'), SITES)),
        ('random', _probe_list((ana.get('probes') or {}).get('random'), SITES),
         _flip_list(cam['patch'].get('random'), SITES)),
        ('all', _probe_list((ana.get('probes') or {}).get('gap_pool'), SITES),
         _flip_list((ana.get('patch') or {}).get('all'), SITES)),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for label, acc, flip in series:
        c = color_for(label)
        ax.plot(xs, acc, marker='o', color=c, lw=1.6)
        ax.plot(xs, flip, marker='s', color=c, lw=1.6, ls='--')
    ax.axhline(0.1, ls=':', c='gray', lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(SITES)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel('probe Acc  /  patch flip')
    ax.set_title('ResNet Grad-CAM: probe vs patch  (○ probe, □ patch)')
    kind_handles = [Line2D([0], [0], color=color_for(s[0]), marker='o', label=s[0])
                    for s in series]
    style_handles = [
        Line2D([0], [0], color='k', marker='o', linestyle='None', label='probe'),
        Line2D([0], [0], color='k', marker='s', linestyle='None', label='patch'),
    ]
    ax.legend(handles=kind_handles + style_handles, ncol=2, fontsize=8)
    fig.tight_layout()
    path = os.path.join(args.out, 'cnn_gradcam_mismatch.png')
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', path)
    if cam.get('probe_cam_background') is None:
        print('note: no CAM-bg probe in JSON yet — squares only until you re-run analyze_gradcam.py')


if __name__ == '__main__':
    main()
