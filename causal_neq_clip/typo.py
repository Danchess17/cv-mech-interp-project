"""Cheap typographic overlay (not ECCV circuit paper).

Overlay a *wrong* class name on a CIFAR image. Measure zero-shot flip to the
written word, then: patch CLS / object tokens from the *clean* image into the
typo image — does the causal handle restore the object class?

  python typo.py --n 40
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import datasets

from clip_wrap import CIFAR10_NAMES, load_clip_zs
from patching import object_background_idx, seq_idx


def overlay_word(pil: Image.Image, word: str) -> Image.Image:
    im = pil.convert('RGB').resize((224, 224))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 36)
    except OSError:
        font = ImageFont.load_default()
    d.text((12, 90), word.upper(), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cifar-dir', default='../data')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--out', default='./results/clip_typo.json')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, image_tf = load_clip_zs(device)
    raw = datasets.CIFAR10(args.cifar_dir, train=False, download=True)

    def to_pixel(pil):
        return image_tf(pil.convert('RGB'))

    n_ok = n_typo_wrong = n_clean_ok = 0
    restore = {k: [] for k in ['cls_last', 'object_last', 'all_last']}
    last = model.depth - 1
    for i in range(min(args.n * 3, len(raw))):
        pil, y = raw[i]
        y = int(y)
        y_txt = (y + 1) % 10
        clean = to_pixel(pil.resize((224, 224)))
        typo = to_pixel(overlay_word(pil, CIFAR10_NAMES[y_txt]))
        logits_c = model(clean.unsqueeze(0).to(device))[0]
        logits_t = model(typo.unsqueeze(0).to(device))[0]
        if int(logits_c.argmax()) != y:
            continue
        n_clean_ok += 1
        if int(logits_t.argmax()) == y_txt:
            n_typo_wrong += 1
        n_ok += 1
        obj, _ = object_background_idx(model, clean, device, k=args.k)
        _, cache_c, _ = model.forward_cache(clean.unsqueeze(0).to(device))
        toks = cache_c[last][0]
        specs = {
            'cls_last': [0],
            'object_last': seq_idx(obj),
            'all_last': list(range(1 + model.num_patches)),
        }
        for name, idx in specs.items():
            idx_t = torch.tensor(idx, dtype=torch.long)
            patched, _, _ = model.forward_cache(
                typo.unsqueeze(0).to(device),
                patch_layer=last, patch_idx=idx_t, patch_vals=toks[idx_t],
            )
            restore[name].append(int(patched[0].argmax().cpu()) == y)
        if n_ok >= args.n:
            break

    out = {
        'n': n_ok,
        'clean_correct': n_clean_ok,
        'typo_wrote_wrong_class': n_typo_wrong / max(n_ok, 1),
        'restore_object_class': {k: sum(v) / max(len(v), 1) for k, v in restore.items()},
        'note': 'Cheap overlay, not head-circuit paper. Restore = patch clean tokens into typo image at last layer.',
    }
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
