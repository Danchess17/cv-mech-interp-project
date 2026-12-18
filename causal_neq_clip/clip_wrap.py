"""CLIP ViT-B/32 zero-shot wrapper: token cache, activation patching, CLS attention."""
from __future__ import annotations

import os
from typing import List, Optional

os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import torch
import torch.nn as nn
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizer

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_image_transform(image_size=224):
    """OpenAI CLIP preprocess without CLIPProcessor (avoids NumPy 1.x / TF import)."""
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

CIFAR10_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]


class ClipZs(nn.Module):
    """Zero-shot CLIP vision with residual-stream cache (token 0 = CLS)."""

    def __init__(self, model: CLIPModel, text_embeds: torch.Tensor, logit_scale: torch.Tensor):
        super().__init__()
        self.vision = model.vision_model
        self.proj = model.visual_projection
        self.register_buffer('text_embeds', text_embeds)
        self.logit_scale = logit_scale
        self.layers = self.vision.encoder.layers
        self.depth = len(self.layers)
        self.dim = model.config.vision_config.hidden_size
        self.patch_size = model.config.vision_config.patch_size
        self.image_size = model.config.vision_config.image_size
        self.grid = self.image_size // self.patch_size
        self.num_patches = self.grid * self.grid

    def tokens_to_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled = self.vision.post_layernorm(tokens[:, 0])
        img = self.proj(pooled)
        img = img / img.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = self.logit_scale.exp()
        return scale * img @ self.text_embeds.T

    def forward_cache(
        self,
        pixel_values: torch.Tensor,
        patch_layer: Optional[int] = None,
        patch_idx: Optional[torch.Tensor] = None,
        patch_vals: Optional[torch.Tensor] = None,
        return_attn_layer: Optional[int] = None,
        cls_edit_layer: Optional[int] = None,
        cls_edit_fn=None,
    ):
        h = self.vision.embeddings(pixel_values)
        h = self.vision.pre_layrnorm(h)
        cache: List[torch.Tensor] = []
        attn_out = None
        for i, layer in enumerate(self.layers):
            want_attn = return_attn_layer == i
            outs = layer(
                h,
                attention_mask=None,
                causal_attention_mask=None,
                output_attentions=want_attn,
            )
            h = outs[0]
            if want_attn:
                attn_out = outs[1]
            if patch_layer == i and patch_idx is not None and patch_vals is not None:
                h = h.clone()
                vals = patch_vals.to(device=h.device, dtype=h.dtype)
                idx = patch_idx.to(device=h.device)
                if vals.dim() == 2:
                    vals = vals.unsqueeze(0).expand(h.size(0), -1, -1)
                h[:, idx] = vals
            if cls_edit_layer == i and cls_edit_fn is not None:
                h = h.clone()
                h[:, 0] = cls_edit_fn(h[:, 0])
            cache.append(h)
        logits = self.tokens_to_logits(h)
        return logits, cache, attn_out

    def forward(self, pixel_values):
        logits, _, _ = self.forward_cache(pixel_values)
        return logits

    @torch.no_grad()
    def cls_attention_map(self, pixel_values, layer=-1):
        layer = layer if layer >= 0 else self.depth + layer
        _, _, attn = self.forward_cache(pixel_values, return_attn_layer=layer)
        # attn: B, heads, T, T
        cls_to = attn[:, :, 0, 1:].mean(dim=1)
        return cls_to.reshape(-1, self.grid, self.grid)


def load_clip_zs(device, model_id='openai/clip-vit-base-patch32'):
    model = CLIPModel.from_pretrained(model_id)
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    model.to(device).eval()
    texts = [f'a photo of a {n}' for n in CIFAR10_NAMES]
    tok = tokenizer(texts, padding=True, return_tensors='pt')
    tok = {k: v.to(device) for k, v in tok.items()}
    with torch.no_grad():
        te = model.get_text_features(**tok)
        te = te / te.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = model.logit_scale.detach()
    wrap = ClipZs(model, te, scale).to(device).eval()
    tf = clip_image_transform(wrap.image_size)
    return wrap, tf
