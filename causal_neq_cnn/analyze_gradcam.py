"""Grad-CAM vs energy as I_k: overlap, probe, patch, ablate. Same ResNet ckpt, no train.

CAM w.r.t. the model's predicted class (saliency of the decision). Not a new thesis:
if CAM ≈ energy or CAM still does not patch-flip late, the energy-proxy slides stand.
If CAM is a real causal map, H6 needs a footnote.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from causal import _pairs, _run, aggregate, logit_diff
from models import STAGE_NAMES, CifarResNet18, gradcam_idx, spatial_energy_idx, take_spatial
from probes import _fit_probe, _spatial_vec


def load_model(ckpt, device):
    model = CifarResNet18(10)
    blob = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    model.to(device).eval()
    acc = blob.get('acc') if isinstance(blob, dict) else None
    print('loaded', ckpt, 'acc', acc)
    return model, acc


def jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    u = len(sa | sb)
    return len(sa & sb) / u if u else 0.0


def overlap_energy_cam(model, imgs, device, frac, n):
    out = {s: [] for s in STAGE_NAMES}
    for i in range(min(n, imgs.size(0))):
        img = imgs[i]
        logits, cache = _run(model, img, device)
        pred = int(logits.argmax())
        for site in STAGE_NAMES:
            e = spatial_energy_idx(cache[site], frac=frac, high=True)
            c = gradcam_idx(model, img, site, pred, device, frac=frac, high=True)
            out[site].append(jaccard(e, c))
    return {s: float(sum(v) / max(len(v), 1)) for s, v in out.items()}


def collect_cam_features(model, loader, device, frac, max_n, high=True):
    xs = {s: [] for s in STAGE_NAMES}
    ys = []
    n = 0
    for imgs, y in loader:
        for bi in range(imgs.size(0)):
            img = imgs[bi]
            logits, cache = _run(model, img, device)
            pred = int(logits.argmax())
            for site in STAGE_NAMES:
                idx = gradcam_idx(model, img, site, pred, device, frac=frac, high=high)
                xs[site].append(_spatial_vec(cache[site], idx).unsqueeze(0))
            ys.append(int(y[bi]))
            n += 1
            if n >= max_n:
                break
        if n >= max_n:
            break
    y = torch.tensor(ys, dtype=torch.long)
    return {s: torch.cat(xs[s]) for s in STAGE_NAMES}, y


def run_cam_patching(model, imgs, ys, device, n_pairs, frac):
    pairs = _pairs(ys, n_pairs)
    kinds = ['cam_object', 'cam_background', 'energy_object', 'random']
    acc = {k: {s: [] for s in STAGE_NAMES} for k in kinds}
    g = torch.Generator()
    for i, j in pairs:
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        src_logits, src_cache = _run(model, src_img, device)
        tgt_logits, _ = _run(model, tgt_img, device)
        src_pred, tgt_pred = int(src_logits.argmax()), int(tgt_logits.argmax())
        for site in STAGE_NAMES:
            smap = src_cache[site]
            h, w = smap.shape[-2:]
            k = max(1, int(round(h * w * frac)))
            idx = {
                'cam_object': gradcam_idx(model, src_img, site, src_pred, device, frac=frac, high=True),
                'cam_background': gradcam_idx(model, src_img, site, src_pred, device, frac=frac, high=False),
                'energy_object': spatial_energy_idx(smap, frac=frac, high=True),
            }
            g.manual_seed((i * 1009 + j * 17 + STAGE_NAMES.index(site)) % (2**31 - 1))
            idx['random'] = torch.randperm(h * w, generator=g)[:k].tolist()
            for kind, idl in idx.items():
                spec = {'kind': 'patch_spatial', 'idx': idl, 'vals': take_spatial(smap, idl)}
                patched, _ = _run(model, tgt_img, device, {'site': site, 'spec': spec})
                acc[kind][site].append({
                    'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': src_pred,
                    'tgt_pred': tgt_pred,
                })
    return {k: {s: aggregate(rows) for s, rows in sites.items()} for k, sites in acc.items()}


def run_cam_ablation(model, imgs, device, n_images, frac):
    acc = {k: {s: [] for s in STAGE_NAMES} for k in
           ['cam_object', 'cam_background', 'energy_object', 'random']}
    g = torch.Generator()
    n = min(n_images, imgs.size(0))
    for i in range(n):
        img = imgs[i]
        logits, cache = _run(model, img, device)
        pred = int(logits.argmax())
        for site in STAGE_NAMES:
            maps = cache[site]
            h, w = maps.shape[-2:]
            k = max(1, int(round(h * w * frac)))
            g.manual_seed((i * 1009 + STAGE_NAMES.index(site)) % (2**31 - 1))
            idx = {
                'cam_object': gradcam_idx(model, img, site, pred, device, frac=frac, high=True),
                'cam_background': gradcam_idx(model, img, site, pred, device, frac=frac, high=False),
                'energy_object': spatial_energy_idx(maps, frac=frac, high=True),
                'random': torch.randperm(h * w, generator=g)[:k].tolist(),
            }
            for kind, idl in idx.items():
                spec = {'kind': 'zero_spatial', 'idx': idl}
                patched, _ = _run(model, img, device, {'site': site, 'spec': spec})
                acc[kind][site].append({
                    'patched_logit_diff': float(patched[pred] - logits[pred]),
                    'patched_pred': int(patched.argmax()),
                    'src_pred': pred,
                    'tgt_pred': pred,
                })
    return {k: {s: aggregate(rows) for s, rows in sites.items()} for k, sites in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='./ckpts/cifar_resnet18.pt')
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out', default='./results/cifar_resnet_gradcam.json')
    p.add_argument('--n-pairs', type=int, default=40)
    p.add_argument('--n-ablate', type=int, default=80)
    p.add_argument('--overlap-n', type=int, default=120)
    p.add_argument('--probe-n', type=int, default=800)
    p.add_argument('--frac', type=float, default=0.25)
    p.add_argument('--batch-size', type=int, default=64)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tf = transforms.ToTensor()
    train_ds = datasets.CIFAR10(args.cifar_dir, train=True, download=True, transform=tf)
    test_ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    model, acc = load_model(args.ckpt, device)

    def take(ds, n):
        xs, ys = [], []
        for x, y in DataLoader(ds, batch_size=args.batch_size, shuffle=False):
            xs.append(x)
            ys.append(y)
            if sum(t.size(0) for t in xs) >= n:
                break
        return torch.cat(xs)[:n], torch.cat(ys)[:n]

    test_imgs, test_ys = take(test_ds, max(args.n_pairs * 4, args.n_ablate, args.overlap_n))

    print('overlap energy ∩ Grad-CAM')
    overlap = overlap_energy_cam(model, test_imgs, device, args.frac, args.overlap_n)
    print(overlap)

    print('CAM probes (n=%d)' % args.probe_n)
    probes_obj, probes_bg = {}, {}
    xtr, ytr = collect_cam_features(model, train_loader, device, args.frac, args.probe_n, high=True)
    xte, yte = collect_cam_features(model, test_loader, device, args.frac, min(400, args.probe_n), high=True)
    for site in STAGE_NAMES:
        probes_obj[site] = _fit_probe(xtr[site], ytr, xte[site], yte, 10, device)
        print('  probe CAM object', site, probes_obj[site])
    xtr, ytr = collect_cam_features(model, train_loader, device, args.frac, args.probe_n, high=False)
    xte, yte = collect_cam_features(model, test_loader, device, args.frac, min(400, args.probe_n), high=False)
    for site in STAGE_NAMES:
        probes_bg[site] = _fit_probe(xtr[site], ytr, xte[site], yte, 10, device)
        print('  probe CAM bg', site, probes_bg[site])

    print('patch')
    patch = run_cam_patching(model, test_imgs, test_ys, device, args.n_pairs, args.frac)
    for k, sites in patch.items():
        print(k, {s: round(v['flip'], 3) for s, v in sites.items()})

    print('ablate')
    ablate = run_cam_ablation(model, test_imgs, device, args.n_ablate, args.frac)
    for k, sites in ablate.items():
        print(k, {s: round(v['flip'], 3) for s, v in sites.items()})

    out = {
        'ckpt_acc': acc,
        'frac': args.frac,
        'n_pairs': args.n_pairs,
        'cam_target': 'predicted class',
        'overlap_jaccard_energy_vs_cam': overlap,
        'probe_cam_object': probes_obj,
        'probe_cam_background': probes_bg,
        'patch': patch,
        'ablate': ablate,
        'notes': 'I_k = top-frac Grad-CAM of predicted class vs energy vs random. Same verbs as analyze.py.',
    }
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
