"""Train TinyViT on counting (paper setup) or CIFAR-10 (H1)."""
from __future__ import annotations

import argparse
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from counting_data import CountingDataset, load_manifest, make_split, save_manifest
from models import counting_vit, n_params


def cifar_train_transform(img_size):
    pad = max(4, img_size // 8)
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomCrop(img_size, padding=pad),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
    ])


def cifar_test_transform(img_size):
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
    ])


def mixup_batch(imgs, labels, alpha):
    if alpha <= 0:
        return imgs, labels, None, 1.0
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    return lam * imgs + (1.0 - lam) * imgs[idx], labels, labels[idx], lam


def maybe_resume(model, path, device):
    if not path:
        return 0, 0.0, None
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    ep = int(blob.get('epoch', 0)) if isinstance(blob, dict) else 0
    acc = float(blob.get('acc', 0.0)) if isinstance(blob, dict) else 0.0
    print(f'resume {path}  epoch={ep}  acc={acc:.4f}  '
          f'opt={"yes" if isinstance(blob, dict) and "opt" in blob else "no"}')
    return ep, acc, blob if isinstance(blob, dict) else None


def accuracy(model, loader, device, max_batches=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            imgs, y = batch[0].to(device), batch[1].to(device)
            pred = model(imgs).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            if max_batches is not None and i + 1 >= max_batches:
                break
    return correct / max(total, 1)


def build_scheduler(opt, epochs, warmup, eta_min):
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / max(warmup, 1)
        t = (ep - warmup) / max(epochs - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
        base = 1.0
        return (eta_min / max(opt.defaults['lr'], 1e-12)) + cosine * (base - eta_min / max(opt.defaults['lr'], 1e-12))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_loop(model, train_loader, test_loader, device, args, ckpt,
               start_epoch=0, best=0.0, blob=None, mixup_alpha=0.0,
               label_smoothing=0.0, drop_path_note='', train_eval_loader=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.999))
    warmup = 0 if blob and 'opt' in (blob or {}) else args.warmup
    sched = build_scheduler(opt, args.epochs, warmup, args.eta_min)
    restored_opt = False
    if blob and blob.get('opt') is not None:
        try:
            opt.load_state_dict(blob['opt'])
            restored_opt = True
            for g in opt.param_groups:
                g['lr'] = min(g['lr'], args.lr)
            print(f'restored optimizer  lr={opt.param_groups[0]["lr"]:.2e}')
        except Exception as e:
            print(f'could not restore optimizer ({e}); using warmup+cosine')
    if not restored_opt and start_epoch > 0:
        print(f'no opt state in ckpt: cosine over {args.epochs} extra epochs, lr={args.lr}')

    os.makedirs(os.path.dirname(ckpt) or '.', exist_ok=True)
    print(f'train cfg  lr={args.lr}  warmup={warmup}  wd={args.weight_decay}  '
          f'clip={args.grad_clip}  mixup={mixup_alpha}  smooth={label_smoothing}  {drop_path_note}')

    for ep in range(args.epochs):
        model.train()
        loss_sum = n = 0
        for batch in tqdm(train_loader, desc=f'ep{start_epoch+ep+1:03d}', leave=False):
            imgs, y = batch[0].to(device), batch[1].to(device)
            imgs, y_a, y_b, lam = mixup_batch(imgs, y, mixup_alpha)
            opt.zero_grad(set_to_none=True)
            logits = model(imgs)
            if y_b is None:
                loss = F.cross_entropy(logits, y_a, label_smoothing=label_smoothing)
            else:
                loss = lam * F.cross_entropy(logits, y_a, label_smoothing=label_smoothing) + (
                    1.0 - lam) * F.cross_entropy(logits, y_b, label_smoothing=label_smoothing)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            loss_sum += loss.item() * imgs.size(0)
            n += imgs.size(0)
        sched.step()
        train_acc = accuracy(model, train_eval_loader or train_loader, device, max_batches=20)
        acc = accuracy(model, test_loader, device)
        lr_now = opt.param_groups[0]['lr']
        print(f'epoch {start_epoch+ep+1:03d}  loss {loss_sum/max(n,1):.4f}  '
              f'train_acc~ {train_acc:.4f}  test_acc {acc:.4f}  lr {lr_now:.2e}')
        payload = {
            'state_dict': model.state_dict(),
            'acc': acc,
            'epoch': start_epoch + ep + 1,
            'opt': opt.state_dict(),
            'best': max(best, acc),
        }
        torch.save(payload, ckpt.replace('.pt', '_last.pt'))
        if acc >= best:
            best = acc
            torch.save(payload, ckpt)
            print(f'  -> saved best {best:.4f}')
    print(f'best test acc {best:.4f} -> {ckpt}')
    return best


def collate_count(batch):
    imgs = torch.stack([b[0] for b in batch])
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    metas = [b[2] for b in batch]
    return imgs, ys, metas


def run_counting(args, device):
    grid = args.img_size // args.patch_size
    train_man = os.path.join(args.out_dir, 'train_manifest.json')
    test_man = os.path.join(args.out_dir, 'test_manifest.json')
    if args.resume and os.path.exists(train_man) and os.path.exists(test_man):
        train_s, meta = load_manifest(train_man)
        test_s, _ = load_manifest(test_man)
        grid, args.patch_size, args.max_count = meta['grid'], meta['patch_size'], meta['max_count']
        args.img_size = grid * args.patch_size
        print(f'reusing manifests  train={len(train_s)} test={len(test_s)}')
    else:
        train_s = make_split(args.n_per_count, args.max_count, grid, seed=args.seed,
                            allow_rect=args.allow_rect)
        test_s = make_split(max(args.n_per_count // 4, 20), args.max_count, grid,
                            seed=args.seed + 1, allow_rect=args.allow_rect)
        save_manifest(train_man, train_s, grid, args.patch_size, args.max_count)
        save_manifest(test_man, test_s, grid, args.patch_size, args.max_count)
    train_ds = CountingDataset(train_s, grid, args.patch_size, args.max_count)
    test_ds = CountingDataset(test_s, grid, args.patch_size, args.max_count)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate_count)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, collate_fn=collate_count)
    model = counting_vit(num_classes=args.max_count, img_size=args.img_size,
                         patch_size=args.patch_size, drop_path=0.0).to(device)
    start_ep, best, blob = maybe_resume(model, args.resume, device)
    print(f'counting ViT params {n_params(model)/1e6:.2f}M  train {len(train_ds)}  test {len(test_ds)}')
    return train_loop(model, train_loader, test_loader, device, args,
                      os.path.join(args.out_dir, 'counting_vit.pt'),
                      start_epoch=start_ep, best=best, blob=blob, mixup_alpha=0.0,
                      label_smoothing=0.0)


def run_cifar(args, device):
    train_ds = datasets.CIFAR10(args.cifar_dir, train=True, download=True,
                                transform=cifar_train_transform(args.img_size))
    test_ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True,
                               transform=cifar_test_transform(args.img_size))
    train_eval_ds = datasets.CIFAR10(args.cifar_dir, train=True, download=False,
                                     transform=cifar_test_transform(args.img_size))
    train_eval_ds = Subset(train_eval_ds, list(range(min(2048, len(train_eval_ds)))))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False,
                                   num_workers=2)
    model = counting_vit(num_classes=10, img_size=args.img_size,
                         patch_size=args.patch_size, drop_path=args.drop_path).to(device)
    start_ep, best, blob = maybe_resume(model, args.resume, device)
    print(f'CIFAR ViT params {n_params(model)/1e6:.2f}M')
    return train_loop(model, train_loader, test_loader, device, args,
                      os.path.join(args.out_dir, 'cifar_vit.pt'),
                      start_epoch=start_ep, best=best, blob=blob,
                      mixup_alpha=args.mixup, label_smoothing=args.label_smoothing,
                      drop_path_note=f'drop_path={args.drop_path}',
                      train_eval_loader=train_eval_loader)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['counting', 'cifar'], default='counting')
    p.add_argument('--out-dir', default='./ckpts')
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--patch-size', type=int, default=8)
    p.add_argument('--max-count', type=int, default=6)
    p.add_argument('--n-per-count', type=int, default=400)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--eta-min', type=float, default=1e-6)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--mixup', type=float, default=0.2)
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--drop-path', type=float, default=0.1)
    p.add_argument('--allow-rect', action='store_true',
                   help='1x3 rectangles as one object (harder; paper setting). Default: only 1x1 squares.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', default='',
                   help='path to .pt to continue training (loads weights + optimizer if saved)')
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.task == 'counting':
        args.mixup = 0.0
        args.label_smoothing = 0.0
        args.drop_path = 0.0
        args.warmup = min(args.warmup, 2)
        run_counting(args, device)
    else:
        run_cifar(args, device)


if __name__ == '__main__':
    main()
