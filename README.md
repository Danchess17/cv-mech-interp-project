# Decode ≠ causal в CV

CIFAR-10, TinyViT и ResNet-18: линейный зонд vs activation patching.

- Отчёт: [REPORT.md](REPORT.md)
- ViT: `causal_neq_vit/`
- CNN: `causal_neq_cnn/`
- CLIP (не в основном отчёте): `causal_neq_clip/`

Данные CIFAR-10 кладутся в `data/` скриптами (`--cifar-dir ../data`, torchvision скачает сам). В git датасет не входит. Общие цвета графиков: `kind_colors.py`.
