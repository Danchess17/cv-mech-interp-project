"""Probes + patching + ablation + Leavitt grid → JSON."""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from causal import run_channel_interventions, run_spatial_ablation, run_spatial_patching
from leavitt import CELL_NAMES, build_groups, channel_stats
from models import CifarResNet18
from probes import probe_channel_groups, probe_spatial_sites


def load_model(ckpt, device):
    model = CifarResNet18(10)
    blob = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    model.to(device).eval()
    acc = blob.get('acc') if isinstance(blob, dict) else None
    print(f'loaded {ckpt} acc={acc}')
    return model, acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='./results')
    p.add_argument('--n-pairs', type=int, default=40)
    p.add_argument('--frac', type=float, default=0.25)
    p.add_argument('--batch-size', type=int, default=64)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tf = transforms.ToTensor()
    train_ds = datasets.CIFAR10(args.cifar_dir, train=True, download=True, transform=tf)
    test_ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model, acc = load_model(args.ckpt, device)

    probes = probe_spatial_sites(model, train_loader, test_loader, device, frac=args.frac)
    print('spatial patching')
    patch = run_spatial_patching(model, test_loader, device, n_pairs=args.n_pairs, frac=args.frac)
    print('spatial ablation')
    ablate = run_spatial_ablation(model, test_loader, device, n_images=max(args.n_pairs * 2, 80),
                                  frac=args.frac)

    print('leavitt channel stats')
    stats = channel_stats(model, train_loader, device, max_images=2000)
    groups = build_groups(stats)
    leavitt_probe = probe_channel_groups(model, train_loader, test_loader, device, groups)
    print('channel patch / ablate')
    leavitt_causal = run_channel_interventions(
        model, test_loader, device, groups, n_pairs=args.n_pairs, n_ablate=max(args.n_pairs * 2, 80),
    )

    out = {
        'task': 'cifar_resnet18',
        'acc': acc,
        'frac': args.frac,
        'n_pairs': args.n_pairs,
        'sites': ['layer1', 'layer2', 'layer3', 'layer4', 'gap'],
        'probes': probes,
        'patch': patch,
        'ablate': ablate,
        'leavitt': {
            'cells': CELL_NAMES,
            'probe': leavitt_probe,
            'patch': leavitt_causal['patch'],
            'ablate': leavitt_causal['ablate'],
            'n_channels': {s: {c: len(groups[s][c]) for c in CELL_NAMES} for s in groups},
        },
        'hypotheses': {
            'H1': 'spatial/GAP probe high but object/bg patch flip low (decode ≠ causal on CNN)',
            'H2': 'GAP vector is the CLS analogue: patching GAP flips; earlier spatial object does not',
            'H3': 'mid-layer object spatial is causal (CNN version of Huang H3)',
            'H4': 'ablation ≠ activation patching on the same units (Leavitt only zeroed)',
            'H5': 'selectivity×magnitude: hi_sel_hi_mag more causal than hi_sel_lo_mag (Leavitt on CIFAR ResNet-18)',
            'H6': 'random spatial ≈ object spatial (control: energy/Grad-CAM proxy is not special)',
        },
        'object_definition': 'top-frac spatial cells by mean |activation| (energy), not Grad-CAM',
    }
    path = os.path.join(args.out, 'cifar_resnet_analysis.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', path)


if __name__ == '__main__':
    main()
