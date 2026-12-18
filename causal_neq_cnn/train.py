"""Train CIFAR-10 ResNet-18 (SGD + cosine). Do not start this from the agent unless asked."""
from __future__ import annotations

import argparse
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from models import CifarResNet18


def train_tf():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])


def test_tf():
    return transforms.Compose([transforms.ToTensor()])


def accuracy(model, loader, device, max_batches=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i, (imgs, y) in enumerate(loader):
            imgs, y = imgs.to(device), y.to(device)
            pred = model(imgs).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            if max_batches is not None and i + 1 >= max_batches:
                break
    return correct / max(total, 1)


def maybe_resume(model, path, device):
    if not path:
        return 0, 0.0, None
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob)
    ep = int(blob.get('epoch', 0)) if isinstance(blob, dict) else 0
    acc = float(blob.get('acc', 0.0)) if isinstance(blob, dict) else 0.0
    print(f'resume {path}  epoch={ep}  acc={acc:.4f}')
    return ep, acc, blob if isinstance(blob, dict) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--out-dir', default='./ckpts')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', default='')
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_ds = datasets.CIFAR10(args.cifar_dir, train=True, download=True, transform=train_tf())
    test_ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=test_tf())
    eval_ds = Subset(
        datasets.CIFAR10(args.cifar_dir, train=True, download=False, transform=test_tf()),
        list(range(2048)),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = CifarResNet18(10).to(device)
    start_ep, best, blob = maybe_resume(model, args.resume, device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          weight_decay=args.weight_decay)
    if blob and blob.get('opt') is not None:
        try:
            opt.load_state_dict(blob['opt'])
            print('restored optimizer')
        except Exception as e:
            print('could not restore optimizer', e)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    ckpt = os.path.join(args.out_dir, 'cifar_resnet18.pt')
    print(f'ResNet-18 CIFAR params {model.n_params()/1e6:.2f}M  device={device}')

    for ep in range(args.epochs):
        model.train()
        loss_sum = n = 0
        for imgs, y in tqdm(train_loader, desc=f'ep{start_ep+ep+1:03d}', leave=False):
            imgs, y = imgs.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(imgs), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * imgs.size(0)
            n += imgs.size(0)
        sched.step()
        train_acc = accuracy(model, eval_loader, device)
        acc = accuracy(model, test_loader, device)
        print(f'epoch {start_ep+ep+1:03d}  loss {loss_sum/max(n,1):.4f}  '
              f'train~ {train_acc:.4f}  test {acc:.4f}  lr {opt.param_groups[0]["lr"]:.2e}')
        payload = {
            'state_dict': model.state_dict(),
            'acc': acc,
            'epoch': start_ep + ep + 1,
            'opt': opt.state_dict(),
            'best': max(best, acc),
        }
        torch.save(payload, ckpt.replace('.pt', '_last.pt'))
        if acc >= best:
            best = acc
            torch.save(payload, ckpt)
            print(f'  -> saved best {best:.4f}')
    print(f'best test acc {best:.4f} -> {ckpt}')


if __name__ == '__main__':
    main()
