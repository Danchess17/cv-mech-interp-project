"""Run probes + activation patching and write JSON for plotting."""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from counting_data import CountingDataset, load_manifest, make_pair_indices
from models import counting_vit
from patching import (
    IK_OBJECT_DEF,
    cifar_object_background_idx,
    normalize_ik,
    run_cifar_patching,
    run_counting_patching,
)
from probes import probe_all_layers
from train import collate_count


def load_model(ckpt, num_classes, img_size, patch_size, device):
    model = counting_vit(num_classes=num_classes, img_size=img_size, patch_size=patch_size)
    blob = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    model.to(device).eval()
    acc = blob.get('acc') if isinstance(blob, dict) else None
    print(f'loaded {ckpt} acc={acc}')
    return model


def analyze_counting(args, device):
    train_s, meta = load_manifest(os.path.join(args.data_dir, 'train_manifest.json'))
    test_s, _ = load_manifest(os.path.join(args.data_dir, 'test_manifest.json'))
    grid, patch_size, max_count = meta['grid'], meta['patch_size'], meta['max_count']
    img_size = grid * patch_size
    model = load_model(args.ckpt, max_count, img_size, patch_size, device)
    train_loader = DataLoader(CountingDataset(train_s, grid, patch_size, max_count),
                              batch_size=64, shuffle=False, collate_fn=collate_count)
    test_loader = DataLoader(CountingDataset(test_s, grid, patch_size, max_count),
                             batch_size=64, shuffle=False, collate_fn=collate_count)
    probes = probe_all_layers(model, train_loader, test_loader, device, n_classes=max_count)
    pairs = make_pair_indices(test_s, n_pairs=args.n_pairs, seed=args.seed)
    print(f'patching on {len(pairs)} clean/corrupt pairs')
    causal = run_counting_patching(model, pairs, grid, patch_size, device)
    out = {
        'task': 'counting',
        'probes': probes,
        'causal': causal,
        'depth': model.depth,
        'n_pairs': len(pairs),
        'hypotheses': {
            'H1': 'same mismatch should appear on CIFAR (see cifar json)',
            'H2': 'CLS causal only late; object tokens causal early/mid',
            'H3': 'mid-layer object A patch flips count despite weak object probe',
        },
    }
    path = os.path.join(args.out, 'counting_analysis.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', path)


class CifarWithAttn(torch.utils.data.Dataset):
    def __init__(self, base, model, device, k=4, ik='attn'):
        self.base = base
        self.model = model
        self.device = device
        self.k = k
        self.ik = normalize_ik(ik)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        obj, bg = cifar_object_background_idx(
            self.model, img, self.device, k=self.k, ik=self.ik,
        )
        g = torch.Generator().manual_seed(int(i) % (2**31 - 1))
        rnd = torch.randperm(self.model.num_patches, generator=g)[: self.k].tolist()
        meta = {'object_patches': obj, 'background_patches': bg, 'random_patches': rnd}
        return img, y, meta


def analyze_cifar(args, device):
    tf = transforms.Compose([transforms.Resize(args.img_size), transforms.ToTensor()])
    train_raw = datasets.CIFAR10(args.cifar_dir, train=True, download=True, transform=tf)
    test_raw = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=tf)
    train_raw = Subset(train_raw, list(range(args.probe_n)))
    test_raw = Subset(test_raw, list(range(max(args.probe_n // 2, 200))))
    model = load_model(args.ckpt, 10, args.img_size, args.patch_size, device)
    ik = normalize_ik(args.ik)
    train_ds = CifarWithAttn(train_raw, model, device, k=args.k, ik=ik)
    test_ds = CifarWithAttn(test_raw, model, device, k=args.k, ik=ik)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, collate_fn=collate_count)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_count)
    probes = probe_all_layers(
        model, train_loader, test_loader, device, n_classes=10,
        kinds=['cls', 'object', 'background', 'random'],
    )
    causal = run_cifar_patching(
        model, test_loader, device, n_pairs=args.n_pairs, k=args.k, ik=ik,
    )
    out = {
        'task': 'cifar',
        'ik': ik,
        'probes': probes,
        'causal': causal,
        'depth': model.depth,
        'n_pairs': args.n_pairs,
        'object_definition': IK_OBJECT_DEF[ik],
    }
    path = os.path.join(args.out, f'cifar_analysis_{ik}.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['counting', 'cifar'], default='counting')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data-dir', default='./ckpts')
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='./results')
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--patch-size', type=int, default=8)
    p.add_argument('--n-pairs', type=int, default=30)
    p.add_argument('--probe-n', type=int, default=2000)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--ik', default='attn',
                   help='CIFAR I_k: attn (CLS attention) or chefer (GAE A⊙∇A). '
                        'Aliases: attention, gradcam, gae, cam.')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.task == 'counting':
        analyze_counting(args, device)
    else:
        analyze_cifar(args, device)


if __name__ == '__main__':
    main()
