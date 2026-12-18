"""Shared colors for I_k kinds across ViT / CNN / CLIP plots and overlays."""

KIND_COLORS = {
    'object': '#1f77b4',      # blue
    'background': '#2ca02c',  # green
    'random': '#ff7f0e',      # orange
    'all': '#d62728',         # red — полный тензор / ручка головы
    'cls': '#d62728',         # как all: горлышко, не кусок карты
    'gap': '#d62728',
    'gap_pool': '#d62728',
}

_ALIASES = {
    'cam object': 'object',
    'cam_object': 'object',
    'energy_object': 'object',
    'energy object': 'object',
    'cam bg': 'background',
    'cam background': 'background',
    'cam_background': 'background',
    'bg': 'background',
    'gap analogue': 'gap',
    'patch gap': 'gap',
}


def color_for(name: str) -> str:
    k = str(name).strip().lower().replace('-', ' ')
    k = _ALIASES.get(k, k)
    k = _ALIASES.get(k, k)
    return KIND_COLORS.get(k, '#888888')
