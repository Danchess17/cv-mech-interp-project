"""Grid-aligned synthetic counting data (Huang & Chang, 2025).

Each ViT patch is fully occupied or empty. Objects are 1x1 squares and
1x3 rectangles. Metadata stores patch indices per object for patching.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class CountingSample:
    count: int
    objects: List[List[int]]  # each object = list of spatial patch indices
    seed: int
    grid_n: int = 64

    @property
    def object_patches(self) -> List[int]:
        idx = []
        for obj in self.objects:
            idx.extend(obj)
        return idx

    @property
    def background_patches(self) -> List[int]:
        used = set(self.object_patches)
        return [i for i in range(self.grid_n) if i not in used]


def _place_objects(rng: random.Random, grid: int, count: int,
                   allow_rect=False) -> List[List[int]]:
    occupied = set()
    objects = []

    def free(cells):
        return all(0 <= c < grid * grid and c not in occupied for c in cells)

    attempts = 0
    while len(objects) < count and attempts < 5000:
        attempts += 1
        r = rng.randrange(grid)
        c = rng.randrange(grid)
        use_rect = allow_rect and rng.random() < 0.4 and count > 1
        if use_rect:
            if c + 2 >= grid:
                continue
            cells = [r * grid + c, r * grid + c + 1, r * grid + c + 2]
        else:
            cells = [r * grid + c]
        if not free(cells):
            continue
        occupied.update(cells)
        objects.append(cells)
    if len(objects) < count:
        raise RuntimeError(f'failed to place {count} objects on {grid}x{grid}')
    return objects


def render(sample: CountingSample, grid: int, patch_size: int) -> torch.Tensor:
    img = torch.ones(3, grid * patch_size, grid * patch_size)
    for obj in sample.objects:
        color = torch.tensor([0.05, 0.05, 0.05]).view(3, 1, 1)
        for p in obj:
            r, c = divmod(p, grid)
            y0, x0 = r * patch_size, c * patch_size
            img[:, y0:y0 + patch_size, x0:x0 + patch_size] = color
    return img


class CountingDataset(Dataset):
    def __init__(self, samples: List[CountingSample], grid: int, patch_size: int,
                 max_count: int):
        self.samples = samples
        self.grid = grid
        self.patch_size = patch_size
        self.max_count = max_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = render(s, self.grid, self.patch_size)
        # labels are 0-indexed: class k predicts count k+1
        y = s.count - 1
        meta = {
            'count': s.count,
            'objects': s.objects,
            'object_patches': s.object_patches,
            'background_patches': [p for p in range(self.grid * self.grid)
                                   if p not in set(s.object_patches)],
        }
        return img, y, meta


def make_split(n_per_count: int, max_count: int, grid: int, seed: int,
               allow_rect: bool = False) -> List[CountingSample]:
    rng = random.Random(seed)
    samples = []
    for count in range(1, max_count + 1):
        for j in range(n_per_count):
            objs = _place_objects(rng, grid, count, allow_rect=allow_rect)
            s = CountingSample(count=count, objects=objs, seed=seed + 1000 * count + j)
            s.grid_n = grid * grid
            samples.append(s)
    rng.shuffle(samples)
    return samples


def save_manifest(path, samples: Sequence[CountingSample], grid, patch_size, max_count):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    payload = {
        'grid': grid,
        'patch_size': patch_size,
        'max_count': max_count,
        'samples': [asdict(s) for s in samples],
    }
    with open(path, 'w') as f:
        json.dump(payload, f)


def load_manifest(path) -> Tuple[List[CountingSample], dict]:
    with open(path) as f:
        payload = json.load(f)
    samples = []
    for d in payload['samples']:
        s = CountingSample(count=d['count'], objects=d['objects'], seed=d['seed'])
        s.grid_n = d.get('grid_n', payload['grid'] ** 2)
        samples.append(s)
    return samples, payload


def make_pair_indices(samples: List[CountingSample], n_pairs: int, seed=0):
    """Clean = two objects, corrupt = first object only (counts 2 vs 1)."""
    rng = random.Random(seed)
    two = [i for i, s in enumerate(samples) if s.count == 2 and len(s.objects) == 2]
    rng.shuffle(two)
    pairs = []
    for i in two[:n_pairs]:
        s = samples[i]
        corrupt = CountingSample(count=1, objects=[s.objects[0]], seed=s.seed + 17)
        corrupt.grid_n = s.grid_n
        pairs.append((s, corrupt))
    return pairs
