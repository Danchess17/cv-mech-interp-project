"""CIFAR ResNet-18 with feature-map cache, spatial/channel patching, Grad-CAM."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torchvision.models import resnet18

STAGE_NAMES = ['layer1', 'layer2', 'layer3', 'layer4']
ALL_SITES = STAGE_NAMES + ['gap']


def create_resnet18(num_classes=10):
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class CifarResNet18(nn.Module):
    """
    Sites:
      layer1..layer4 — conv feature maps [B, C, H, W]
      gap — pooled vector [B, C] (CLS analogue: the only input to the head)
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.m = create_resnet18(num_classes)
        self.num_classes = num_classes

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _apply_map(self, feat: torch.Tensor, spec: dict) -> torch.Tensor:
        kind = spec['kind']
        if kind == 'none':
            return feat
        if kind == 'zero_channels':
            out = feat.clone()
            out[:, spec['idx']] = 0
            return out
        if kind == 'zero_spatial':
            out = feat.clone()
            b, c, h, w = out.shape
            flat = out.view(b, c, h * w)
            flat[:, :, spec['idx']] = 0
            return out
        if kind == 'patch_channels':
            out = feat.clone()
            vals = spec['vals'].to(device=out.device, dtype=out.dtype)
            if vals.dim() == 3:
                vals = vals.unsqueeze(0).expand(out.size(0), -1, -1, -1)
            out[:, spec['idx']] = vals
            return out
        if kind == 'patch_spatial':
            out = feat.clone()
            b, c, h, w = out.shape
            flat = out.view(b, c, h * w)
            vals = spec['vals'].to(device=out.device, dtype=out.dtype)
            if vals.dim() == 2:
                vals = vals.unsqueeze(0).expand(b, -1, -1)
            flat[:, :, spec['idx']] = vals
            return out
        if kind == 'patch_all':
            vals = spec['vals'].to(device=feat.device, dtype=feat.dtype)
            if vals.dim() == 3:
                vals = vals.unsqueeze(0).expand(feat.size(0), -1, -1, -1)
            return vals
        if kind == 'add_spatial':
            out = feat.clone()
            b, c, h, w = out.shape
            flat = out.view(b, c, h * w)
            d = spec['delta'].to(device=out.device, dtype=out.dtype)
            if d.dim() == 2:
                d = d.unsqueeze(0)
            flat[:, :, spec['idx']] = flat[:, :, spec['idx']] + d
            return out
        if kind == 'add_all':
            d = spec['delta'].to(device=feat.device, dtype=feat.dtype)
            if d.dim() == 3:
                d = d.unsqueeze(0)
            return feat + d
        raise ValueError(kind)

    def forward_cache(self, x, intervene: Optional[dict] = None):
        """
        intervene = {site, spec} applied *after* that stage
          site: layer1..layer4 | gap
          spec: see _apply_map; for gap, kind in {zero, patch}
        """
        m = self.m
        x = m.relu(m.bn1(m.conv1(x)))
        x = m.maxpool(x)
        cache: Dict[str, torch.Tensor] = {}
        for name in STAGE_NAMES:
            x = getattr(m, name)(x)
            if intervene and intervene.get('site') == name:
                x = self._apply_map(x, intervene['spec'])
            cache[name] = x
        gap = m.avgpool(x).flatten(1)
        if intervene and intervene.get('site') == 'gap':
            spec = intervene['spec']
            if spec['kind'] == 'zero':
                gap = torch.zeros_like(gap)
            elif spec['kind'] == 'patch':
                vals = spec['vals'].to(device=gap.device, dtype=gap.dtype)
                if vals.dim() == 1:
                    vals = vals.unsqueeze(0).expand(gap.size(0), -1)
                gap = vals
            elif spec['kind'] == 'add':
                d = spec['delta'].to(device=gap.device, dtype=gap.dtype)
                if d.dim() == 1:
                    d = d.unsqueeze(0)
                gap = gap + d
        cache['gap'] = gap
        logits = m.fc(gap)
        return logits, cache

    def forward(self, x):
        logits, _ = self.forward_cache(x)
        return logits


@torch.no_grad()
def spatial_energy_idx(maps: torch.Tensor, frac=0.25, high=True) -> List[int]:
    """maps: [C, H, W] → flatten indices of top/bottom energy cells."""
    energy = maps.detach().abs().mean(0).reshape(-1)
    n = energy.numel()
    k = max(1, int(round(n * frac)))
    if high:
        return torch.topk(energy, k=k).indices.tolist()
    return torch.topk(-energy, k=k).indices.tolist()


def gradcam_map(model: CifarResNet18, img: torch.Tensor, site: str,
                class_idx: Optional[int], device) -> torch.Tensor:
    """Grad-CAM heatmap [H, W] at `site` for predicted (or given) class."""
    model.eval()
    img = img.unsqueeze(0).to(device) if img.dim() == 3 else img.to(device)
    img = img.detach().requires_grad_(True)
    with torch.enable_grad():
        logits, cache = model.forward_cache(img)
        maps = cache[site]
        maps.retain_grad()
        cls = int(class_idx if class_idx is not None else logits.argmax(1).item())
        logits[0, cls].backward()
        grad = maps.grad[0]
        w = grad.mean(dim=(1, 2), keepdim=True)
        cam = (w * maps[0]).sum(0).relu()
    return cam.detach().cpu()


def gradcam_idx(model: CifarResNet18, img: torch.Tensor, site: str,
                class_idx: Optional[int], device, frac=0.25, high=True) -> List[int]:
    """Top/bottom spatial cells by Grad-CAM at `site` (layer1..layer4)."""
    cam = gradcam_map(model, img, site, class_idx, device).reshape(-1)
    n = cam.numel()
    k = max(1, int(round(n * frac)))
    if high:
        return torch.topk(cam, k=k).indices.tolist()
    return torch.topk(-cam, k=k).indices.tolist()


def take_spatial(maps: torch.Tensor, idx: List[int]) -> torch.Tensor:
    """[C,H,W] → [C, K] values at flattened spatial idx."""
    c, h, w = maps.shape
    return maps.view(c, h * w)[:, idx]


def take_channels(maps: torch.Tensor, idx: List[int]) -> torch.Tensor:
    """[C,H,W] → [K,H,W]."""
    return maps[idx]
