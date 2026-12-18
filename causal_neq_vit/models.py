"""Small ViT with cached residual-stream tokens for probing and patching."""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, return_attn=False):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        out = self.proj_drop(self.proj(out))
        if return_attn:
            return out, attn
        return out


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, proj_drop=drop)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x, return_attn=False):
        if return_attn:
            attn_out, attn = self.attn(self.norm1(x), return_attn=True)
            x = x + self.drop_path(attn_out)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x, attn
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TinyViT(nn.Module):
    """ViT-Tiny-like encoder. Token 0 is CLS; tokens 1..N are spatial patches."""

    def __init__(self, img_size=64, patch_size=8, in_chans=3, num_classes=8,
                 dim=192, depth=12, num_heads=3, mlp_ratio=4.0, drop=0.0,
                 drop_path=0.0):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid
        self.dim = dim
        self.depth = depth

        self.patch_embed = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, dim))
        self.pos_drop = nn.Dropout(drop)
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio=mlp_ratio, drop=drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module)

    @staticmethod
    def _init_module(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _tokens(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        return x

    def forward_cache(self, x, patch_layer: Optional[int] = None,
                      patch_idx: Optional[torch.Tensor] = None,
                      patch_vals: Optional[torch.Tensor] = None,
                      return_attn_layer: Optional[int] = None):
        """
        Returns logits, list of post-block tokens (len=depth), optional attn.

        Patching: after `patch_layer` (0-indexed), overwrite tokens at
        `patch_idx` (LongTensor of spatial-or-cls indices into sequence)
        with `patch_vals` of shape [B, K, D] or [K, D].
        """
        tokens = self._tokens(x)
        cache: List[torch.Tensor] = []
        attn_out = None
        for i, blk in enumerate(self.blocks):
            if return_attn_layer == i:
                tokens, attn_out = blk(tokens, return_attn=True)
            else:
                tokens = blk(tokens)
            if patch_layer == i and patch_idx is not None and patch_vals is not None:
                tokens = tokens.clone()
                vals = patch_vals.to(device=tokens.device, dtype=tokens.dtype)
                idx = patch_idx.to(device=tokens.device)
                if vals.dim() == 2:
                    vals = vals.unsqueeze(0).expand(tokens.size(0), -1, -1)
                tokens[:, idx] = vals
            cache.append(tokens)
        logits = self.head(self.norm(tokens)[:, 0])
        return logits, cache, attn_out

    def forward(self, x):
        logits, _, _ = self.forward_cache(x)
        return logits

    @torch.no_grad()
    def cls_attention_map(self, x, layer=-1):
        """Mean attention from CLS to spatial tokens, shape [B, grid, grid]."""
        layer = layer if layer >= 0 else self.depth + layer
        _, _, attn = self.forward_cache(x, return_attn_layer=layer)
        # attn: B, heads, T, T ; query CLS -> keys spatial
        cls_to = attn[:, :, 0, 1:].mean(dim=1)
        return cls_to.reshape(-1, self.grid, self.grid)

    def chefer_cls_patch_scores(self, x, layer=-1, class_idx=None):
        """Chefer GAE (ICCV 2021): mean_h ReLU(A ⊙ ∇logit) CLS→patches, shape [N].

        `x` is one image [C,H,W] or batch [1,C,H,W]. Class defaults to ŷ.
        Last-block attention into CLS has gradient; last-block patch tokens do not.
        """
        self.eval()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(next(self.parameters()).device)
        layer = layer if layer >= 0 else self.depth + layer
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits, _, attn = self.forward_cache(x, return_attn_layer=layer)
            if attn is None:
                raise RuntimeError('no attn; return_attn_layer failed')
            attn.retain_grad()
            cls = int(class_idx if class_idx is not None else logits.argmax(1).item())
            logits[0, cls].backward()
            if attn.grad is None:
                raise RuntimeError('no grad on attention')
            rel = (attn.detach() * attn.grad).relu().mean(dim=1)
            scores = rel[0, 0, 1:]
        return scores.detach(), cls


def counting_vit(num_classes, img_size=64, patch_size=8, drop_path=0.0, **kwargs):
    return TinyViT(img_size=img_size, patch_size=patch_size, num_classes=num_classes,
                   drop_path=drop_path, **kwargs)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
