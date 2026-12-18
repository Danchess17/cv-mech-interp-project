"""Activation patching + Act×Grad attribution on CLIP tokens."""
from __future__ import annotations

from typing import Dict, List

import torch

from clip_wrap import ClipZs


def seq_idx(spatial) -> List[int]:
    if isinstance(spatial, torch.Tensor):
        spatial = spatial.tolist()
    return [1 + int(p) for p in spatial]


@torch.no_grad()
def object_background_idx(model: ClipZs, pixel, device, k=4):
    if pixel.dim() == 3:
        pixel = pixel.unsqueeze(0)
    amap = model.cls_attention_map(pixel.to(device), layer=-1)[0]
    flat = amap.reshape(-1)
    obj = torch.topk(flat, k=min(k, flat.numel())).indices.tolist()
    bg = torch.topk(-flat, k=min(k, flat.numel())).indices.tolist()
    return obj, bg


def logit_diff(logits: torch.Tensor, src_y: int, tgt_y: int) -> float:
    return float(logits[src_y] - logits[tgt_y])


@torch.no_grad()
def _run(model, pixel, device, **patch):
    if pixel.dim() == 3:
        pixel = pixel.unsqueeze(0)
    logits, cache, _ = model.forward_cache(pixel.to(device), **patch)
    return logits[0].cpu(), [t[0].cpu() for t in cache]


def patch_effect(model, src, tgt, src_y, tgt_y, layer, token_idx, device):
    src_logits, src_cache = _run(model, src, device)
    tgt_logits, _ = _run(model, tgt, device)
    if not token_idx:
        return {
            'patched_logit_diff': logit_diff(tgt_logits, src_y, tgt_y),
            'src_pred': int(src_logits.argmax()),
            'tgt_pred': int(tgt_logits.argmax()),
            'patched_pred': int(tgt_logits.argmax()),
        }
    idx = torch.tensor(token_idx, dtype=torch.long)
    vals = src_cache[layer][idx]
    patched, _ = _run(model, tgt, device, patch_layer=layer, patch_idx=idx, patch_vals=vals)
    return {
        'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
        'src_pred': int(src_logits.argmax()),
        'tgt_pred': int(tgt_logits.argmax()),
        'patched_pred': int(patched.argmax()),
    }


def aggregate(rows: List[dict]) -> dict:
    n = max(len(rows), 1)
    return {
        'logit_diff': sum(r['patched_logit_diff'] for r in rows) / n,
        'flip': sum(int(r['patched_pred'] == r['src_pred']) for r in rows) / n,
    }


@torch.no_grad()
def run_patching(model: ClipZs, pixels, ys, metas, device, n_pairs=40, k=4):
    pairs = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= n_pairs:
                break
        if len(pairs) >= n_pairs:
            break
    kinds = ['cls', 'object', 'background', 'random', 'all']
    acc = {k: [[] for _ in range(model.depth)] for k in kinds}
    g = torch.Generator().manual_seed(0)
    for i, j in pairs:
        src, tgt = pixels[i], pixels[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        obj = seq_idx(metas['object'][i])
        bg = seq_idx(metas['background'][i])
        rnd = (1 + torch.randperm(model.num_patches, generator=g)[:k]).tolist()
        idx_map = {
            'cls': [0],
            'object': obj,
            'background': bg,
            'random': rnd,
            'all': list(range(1 + model.num_patches)),
        }
        for kind, idx in idx_map.items():
            for layer in range(model.depth):
                acc[kind][layer].append(
                    patch_effect(model, src, tgt, src_y, tgt_y, layer, idx, device)
                )
    return {kind: [aggregate(acc[kind][L]) for L in range(model.depth)] for kind in kinds}


def act_grad_scores(model: ClipZs, pixel, y, device, layer: int):
    """Activation×Gradient on tokens at `layer` for logit[y]. Returns [T] scores."""
    model.eval()
    if pixel.dim() == 3:
        pixel = pixel.unsqueeze(0)
    pixel = pixel.to(device)
    logits, cache, _ = model.forward_cache(pixel)
    h = cache[layer].detach().requires_grad_(True)

    def from_h(tokens):
        x = tokens
        for i, blk in enumerate(model.layers):
            if i <= layer:
                continue
            x = blk(x, attention_mask=None, causal_attention_mask=None, output_attentions=False)[0]
        return model.tokens_to_logits(x)

    logit = from_h(h)[0, int(y)]
    grad = torch.autograd.grad(logit, h)[0]
    return (h * grad).sum(-1)[0].detach().cpu()
