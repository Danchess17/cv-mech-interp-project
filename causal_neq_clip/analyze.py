"""CLIP zero-shot CIFAR: probes + activation patching + Act×Grad vs patch."""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
import numpy as np
from PIL import Image

from clip_wrap import CIFAR10_NAMES, load_clip_zs
from patching import act_grad_scores, object_background_idx, run_patching, seq_idx
from probes import probe_all


class CifarClip(torch.utils.data.Dataset):
    def __init__(self, base, image_tf, model, device, k=4):
        self.base = base
        self.image_tf = image_tf
        self.model = model
        self.device = device
        self.k = k

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        elif not isinstance(img, Image.Image):
            img = img.convert('RGB')
        pixel = self.image_tf(img.convert('RGB'))
        obj, bg = object_background_idx(self.model, pixel, self.device, k=self.k)
        return pixel, int(y), {'object': obj, 'background': bg}


def collate(batch):
    pix = torch.stack([b[0] for b in batch])
    y = torch.tensor([b[1] for b in batch], dtype=torch.long)
    obj = [b[2]['object'] for b in batch]
    bg = [b[2]['background'] for b in batch]
    return pix, y, {'object': obj, 'background': bg}


@torch.no_grad()
def zero_shot_acc(model, loader, device, max_batches=None):
    correct = total = 0
    for i, (pix, y, _) in enumerate(loader):
        pred = model(pix.to(device)).argmax(1).cpu()
        correct += int((pred == y).sum())
        total += y.size(0)
        if max_batches is not None and i + 1 >= max_batches:
            break
    return correct / max(total, 1)


def attribution_summary(model, loader, device, n=40):
    """Mean |Act×Grad| on CLS vs object vs background vs random at last layer."""
    model.eval()
    buckets = {k: [] for k in ['cls', 'object', 'background', 'random']}
    n_done = 0
    g = torch.Generator().manual_seed(0)
    for pix, y, meta in loader:
        for bi in range(pix.size(0)):
            scores = act_grad_scores(model, pix[bi], int(y[bi]), device, layer=model.depth - 1)
            obj = seq_idx(meta['object'][bi])
            bg = seq_idx(meta['background'][bi])
            rnd = (1 + torch.randperm(model.num_patches, generator=g)[: len(obj)]).tolist()
            buckets['cls'].append(float(scores[0].abs()))
            buckets['object'].append(float(scores[obj].abs().mean()) if obj else 0.0)
            buckets['background'].append(float(scores[bg].abs().mean()) if bg else 0.0)
            buckets['random'].append(float(scores[rnd].abs().mean()) if rnd else 0.0)
            n_done += 1
            if n_done >= n:
                break
        if n_done >= n:
            break
    return {k: sum(v) / max(len(v), 1) for k, v in buckets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='./results')
    p.add_argument('--n-pairs', type=int, default=30)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--probe-n', type=int, default=1500)
    p.add_argument('--model-id', default='openai/clip-vit-base-patch32')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', device)
    model, image_tf = load_clip_zs(device, args.model_id)

    train_raw = datasets.CIFAR10(args.cifar_dir, train=True, download=True)
    test_raw = datasets.CIFAR10(args.cifar_dir, train=False, download=True)
    train_ds = CifarClip(Subset(train_raw, list(range(args.probe_n))), image_tf, model, device, k=args.k)
    test_ds = CifarClip(Subset(test_raw, list(range(max(args.probe_n // 3, 400)))), image_tf, model, device, k=args.k)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate)

    zs = zero_shot_acc(model, test_loader, device, max_batches=20)
    print(f'zero-shot CIFAR-10 acc ~ {zs:.3f} (subset)')

    probes = probe_all(model, train_loader, test_loader, device)
    print('activation patching')
    # reuse first batches of test as pixel bank
    pixs, ys, metas = [], [], []
    for pix, y, meta in test_loader:
        pixs.append(pix)
        ys.append(y)
        metas.append(meta)
        if sum(t.size(0) for t in pixs) >= args.n_pairs * 4:
            break
    pixels = torch.cat(pixs)
    ycat = torch.cat(ys)
    obj = []
    bg = []
    for m in metas:
        obj.extend(m['object'])
        bg.extend(m['background'])
    meta_flat = {'object': obj, 'background': bg}
    causal = run_patching(model, pixels, ycat, meta_flat, device, n_pairs=args.n_pairs, k=args.k)
    print('Act×Grad last layer')
    attr = attribution_summary(model, test_loader, device, n=min(40, args.n_pairs))

    out = {
        'task': 'clip_cifar_zeroshot',
        'model': args.model_id,
        'zero_shot_acc_subset': zs,
        'probes': probes,
        'causal': causal,
        'attribution_abs': attr,
        'depth': model.depth,
        'n_pairs': args.n_pairs,
        'k': args.k,
        'object_definition': 'top-k CLS-attention patches at last vision layer',
        'hypotheses': {
            'H1': 'CLIP zero-shot: high probe on patches/CLS, patch-object flip low, CLS flip high late',
            'H2': 'CLS causal only late (same as TinyViT CIFAR classification head)',
            'H_attr': 'Act×Grad |score| ranks CLS high; compare to real patch flip (faithfulness)',
        },
        'note': 'Not typographic-circuit reproduction. Same decode≠causal protocol on frozen CLIP.',
    }
    path = os.path.join(args.out, 'clip_analysis.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', path)


if __name__ == '__main__':
    main()
