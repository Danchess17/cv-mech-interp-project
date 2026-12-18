"""Activation patching (Huang & Chang 2025, experiments 1–6)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from counting_data import CountingSample, render


@torch.no_grad()
def _run(model, img, device, **patch):
    img = img.unsqueeze(0).to(device)
    logits, cache, _ = model.forward_cache(img, **patch)
    return logits[0].cpu(), [t[0].cpu() for t in cache]


def logit_diff(logits: torch.Tensor, src_class: int, tgt_class: int) -> float:
    return float(logits[src_class] - logits[tgt_class])


def patch_effect(model, src_img, tgt_img, src_y, tgt_y, layer, token_idx, device):
    """Replace tgt tokens at `token_idx` after `layer` with src activations."""
    src_logits, src_cache = _run(model, src_img, device)
    tgt_logits, _ = _run(model, tgt_img, device)
    if not token_idx:
        return {
            'src_logit_diff': logit_diff(src_logits, src_y, tgt_y),
            'tgt_logit_diff': logit_diff(tgt_logits, src_y, tgt_y),
            'patched_logit_diff': logit_diff(tgt_logits, src_y, tgt_y),
            'src_pred': int(src_logits.argmax()),
            'tgt_pred': int(tgt_logits.argmax()),
            'patched_pred': int(tgt_logits.argmax()),
        }
    idx = torch.tensor(token_idx, dtype=torch.long)
    vals = src_cache[layer][idx]
    patched, _ = _run(model, tgt_img, device, patch_layer=layer, patch_idx=idx, patch_vals=vals)
    return {
        'src_logit_diff': logit_diff(src_logits, src_y, tgt_y),
        'tgt_logit_diff': logit_diff(tgt_logits, src_y, tgt_y),
        'patched_logit_diff': logit_diff(patched, src_y, tgt_y),
        'src_pred': int(src_logits.argmax()),
        'tgt_pred': int(tgt_logits.argmax()),
        'patched_pred': int(patched.argmax()),
    }


def seq_idx(spatial_patches: Sequence[int]) -> List[int]:
    """Spatial patch index -> sequence index (CLS is 0)."""
    return [1 + int(p) for p in spatial_patches]


def counting_experiments_for_pair(model, clean: CountingSample, corrupt: CountingSample,
                                  grid, patch_size, device):
    """
    Paper pairs: clean count=2 (objects A,B), corrupt count=1 (object A only).
    Labels are 0-indexed: class 0 = count 1, class 1 = count 2.
    """
    clean_img = render(clean, grid, patch_size)
    corrupt_img = render(corrupt, grid, patch_size)
    src_y, tgt_y = clean.count - 1, corrupt.count - 1  # 1, 0
    obj_a = seq_idx(clean.objects[0])
    obj_b = seq_idx(clean.objects[1]) if len(clean.objects) > 1 else []
    empty_b = seq_idx(clean.objects[1])  # same locations, empty in corrupt
    specs = {
        'objB_clean_into_corrupt': dict(src=clean_img, tgt=corrupt_img,
                                        src_y=src_y, tgt_y=tgt_y, idx=obj_b),
        'emptyB_corrupt_into_clean': dict(src=corrupt_img, tgt=clean_img,
                                          src_y=tgt_y, tgt_y=src_y, idx=empty_b),
        'objA_clean_into_corrupt': dict(src=clean_img, tgt=corrupt_img,
                                        src_y=src_y, tgt_y=tgt_y, idx=obj_a),
        'objA_corrupt_into_clean': dict(src=corrupt_img, tgt=clean_img,
                                        src_y=tgt_y, tgt_y=src_y, idx=obj_a),
        'cls_clean_into_corrupt': dict(src=clean_img, tgt=corrupt_img,
                                       src_y=src_y, tgt_y=tgt_y, idx=[0]),
        'cls_corrupt_into_clean': dict(src=corrupt_img, tgt=clean_img,
                                       src_y=tgt_y, tgt_y=src_y, idx=[0]),
    }
    depth = model.depth
    out: Dict[str, List[dict]] = {k: [] for k in specs}
    for name, sp in specs.items():
        for layer in range(depth):
            out[name].append(patch_effect(
                model, sp['src'], sp['tgt'], sp['src_y'], sp['tgt_y'],
                layer, sp['idx'], device,
            ))
    return out


def aggregate_flip_and_delta(records: List[dict], toward_src=True) -> dict:
    """Mean patched logit-diff and flip rate (prediction matches source)."""
    n = len(records)
    if n == 0:
        return {'logit_diff': 0.0, 'flip': 0.0}
    ld = sum(r['patched_logit_diff'] for r in records) / n
    flip = sum(int(r['patched_pred'] == r['src_pred']) for r in records) / n
    return {'logit_diff': ld, 'flip': flip}


def run_counting_patching(model, pairs, grid, patch_size, device):
    """pairs: list of (clean_sample, corrupt_sample)."""
    names = None
    buckets: Dict[str, List[List[dict]]] = {}
    for clean, corrupt in pairs:
        exp = counting_experiments_for_pair(model, clean, corrupt, grid, patch_size, device)
        names = list(exp.keys())
        for k, layer_rows in exp.items():
            buckets.setdefault(k, [[] for _ in range(model.depth)])
            for L, row in enumerate(layer_rows):
                buckets[k][L].append(row)
    summary = {}
    for k, per_layer in buckets.items():
        summary[k] = [aggregate_flip_and_delta(rows) for rows in per_layer]
    return summary


IK_CHOICES = ('attn', 'chefer')
IK_ALIASES = {'gradcam': 'chefer', 'gae': 'chefer', 'attention': 'attn', 'cam': 'chefer'}
IK_OBJECT_DEF = {
    'attn': 'top-k CLS-attention patches at last layer',
    'chefer': 'top-k Chefer GAE (A⊙∇A, CLS→patches) at last layer, class=ŷ',
}


def normalize_ik(ik: str) -> str:
    k = (ik or 'attn').strip().lower()
    k = IK_ALIASES.get(k, k)
    if k not in IK_CHOICES:
        raise ValueError(f'ik must be attn|chefer, got {ik!r}')
    return k


def cifar_object_background_idx(model, img, device, k=4, layer=-1, class_idx=None, ik='attn'):
    """Spatial top-k / bottom-k. `ik=attn` (old) or `ik=chefer` (GAE)."""
    ik = normalize_ik(ik)
    img = img.to(device)
    if ik == 'chefer':
        scores, _ = model.chefer_cls_patch_scores(img, layer=layer, class_idx=class_idx)
        flat = scores.reshape(-1)
    else:
        with torch.no_grad():
            amap = model.cls_attention_map(img.unsqueeze(0), layer=layer)[0]
        flat = amap.reshape(-1)
    k = min(k, flat.numel())
    obj = torch.topk(flat, k=k).indices.tolist()
    bg = torch.topk(-flat, k=k).indices.tolist()
    return obj, bg


def run_cifar_patching(model, loader, device, n_pairs=40, k=4, ik='attn'):
    """
    H1/H2 on classification: source and target images of different classes.
    Patch CLS / object / background tokens from source into target.
    object/background from `ik` (attn or chefer).
    """
    ik = normalize_ik(ik)
    model.eval()
    imgs, ys = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        imgs.append(x)
        ys.append(y)
        if sum(t.size(0) for t in imgs) >= n_pairs * 4:
            break
    imgs = torch.cat(imgs)
    ys = torch.cat(ys)
    pairs = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= n_pairs:
                break
        if len(pairs) >= n_pairs:
            break

    kinds = ['cls', 'object', 'background', 'random']
    summary = {k: [{'logit_diff': 0.0, 'flip': 0.0} for _ in range(model.depth)] for k in kinds}
    acc = {k: [[] for _ in range(model.depth)] for k in kinds}
    g = torch.Generator()

    for i, j in pairs:
        src_img, tgt_img = imgs[i], imgs[j]
        src_y, tgt_y = int(ys[i]), int(ys[j])
        obj, bg = cifar_object_background_idx(model, src_img, device, k=k, ik=ik)
        g.manual_seed((i * 1009) % (2**31 - 1))
        rnd = torch.randperm(model.num_patches, generator=g)[:k].tolist()
        idx_map = {
            'cls': [0],
            'object': seq_idx(obj),
            'background': seq_idx(bg),
            'random': seq_idx(rnd),
        }
        for kind, idx in idx_map.items():
            for layer in range(model.depth):
                row = patch_effect(model, src_img, tgt_img, src_y, tgt_y, layer, idx, device)
                acc[kind][layer].append(row)

    for kind in kinds:
        summary[kind] = [aggregate_flip_and_delta(acc[kind][L]) for L in range(model.depth)]
    return summary
