"""Ordinary Grad-CAM overlay on a CIFAR image (ResNet-18), all stages.

  python viz_gradcam.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --index 12
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

from analyze import load_model
from models import STAGE_NAMES, gradcam_map

CIFAR_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]


def to_np(img):
    return img.detach().cpu().permute(1, 2, 0).numpy()


def overlay(img_hwc, cam_hw, alpha=0.5):
    cam = cam_hw.astype(np.float64)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    h, w, _ = img_hwc.shape
    cam_u = np.kron(cam, np.ones((h // cam.shape[0], w // cam.shape[1])))
    if cam_u.shape[0] != h or cam_u.shape[1] != w:
        ys = (np.arange(h) * cam.shape[0] / h).astype(int)
        xs = (np.arange(w) * cam.shape[1] / w).astype(int)
        cam_u = cam[np.ix_(ys, xs)]
    heat = plt.cm.jet(cam_u)[..., :3]
    return np.clip((1 - alpha) * img_hwc + alpha * heat, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--index', type=int, default=12)
    p.add_argument('--out', default='./figures/cnn_gradcam.png')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = datasets.CIFAR10(args.cifar_dir, train=False, download=True, transform=transforms.ToTensor())
    img, y = ds[args.index]
    model, _ = load_model(args.ckpt, device)
    with torch.no_grad():
        pred = int(model(img.unsqueeze(0).to(device)).argmax(1))
    vis = to_np(img)
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.2))
    axes[0].imshow(vis, interpolation='nearest')
    axes[0].set_title(f'input\ny={CIFAR_NAMES[y]}\npred={CIFAR_NAMES[pred]}')
    axes[0].axis('off')
    for ax, site in zip(axes[1:], STAGE_NAMES):
        cam = gradcam_map(model, img, site, pred, device).numpy()
        ax.imshow(overlay(vis, cam), interpolation='nearest')
        ax.set_title(f'{site}\nGrad-CAM {cam.shape[0]}×{cam.shape[1]}')
        ax.axis('off')
    fig.suptitle('ResNet-18 Grad-CAM to predicted class (jet overlay)', fontsize=10, y=1.04)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
