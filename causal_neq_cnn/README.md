# Decode ≠ causal на CNN (ResNet-18, CIFAR-10)

Продолжение `../causal_neq_vit` (ViT). Тот же тезис, другие единицы: **пространственные клетки**, **GAP-вектор** (аналог CLS), **каналы**.

**План презентации всего проекта** (название, цель, safety, опыты, графики, атаки/защиты):  
[`../causal_neq_vit/README.md` → «План презентации»](../causal_neq_vit/README.md#план-презентации-весь-проект-vit--cnn--asr).

Leavitt et al. 2022 (*Much Easier Said Than Done*) на ImageNet (AlexNet/VGG/ResNet101) показали: линейный зонд любит **селективные** юниты, а абляция бьёт по **селективным и активным**. Они **не** делали activation patching, **не** трогали пространство (только каналы), **не** CIFAR с нуля, и сами пишут, что не смотрели каузальность глубже выхода.

## Гипотезы

| ID | Что проверяем | Откуда |
|----|----------------|--------|
| H1 | Класс читается из object/фона/GAP, но патч object/фона не переворачивает ответ | наш ViT + Leavitt |
| H2 | Ручка головы — **GAP** (как поздний CLS). Ранние карты — черновик | H2 с ViT, переписано под CNN |
| H3 | В середине пространственный «объект» каузален | Huang H3 на CNN |
| **H4** | **Зануление ≠ патч** тех же клеток/каналов | дыра Leavitt (только zero) |
| **H5** | Каузальность в клетке **hi-sel × hi-mag**, зонд — во всей hi-sel | реплика Leavitt на CIFAR ResNet-18 |
| H6 | Random-k ≈ object (energy-прокси не особая ручка) | контроль, которого не было на ViT |

Новизна относительно Leavitt: **патч vs абляция**, **пространство vs канал**, маленькая сеть **с нуля** на CIFAR, те же графики mismatch, что у ViT.

«Object» в основном прогоне = top 25% клеток по средней \|активации\| (energy). Настоящий Grad-CAM к классу предсказания — отдельный контроль `analyze_gradcam.py`, не ядро доклада.

## Запуск (ты сам, GPU)

```bash
cd /home/daniel/sber/ai-safety/causal_neq_cnn

# обучение ~90%+ на CIFAR-10, ResNet-18 без ImageNet-весов
python train.py --cifar-dir ../data --out-dir ./ckpts --epochs 100

# дым (2 эпохи) — не для гипотез
python train.py --cifar-dir ../data --out-dir ./ckpts_smoke --epochs 2

python analyze.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --out ./results --n-pairs 40
python plot_results.py --json ./results/cifar_resnet_analysis.json --out ./figures

# контроль: Grad-CAM vs energy как I_k (тот же ckpt)
python analyze_gradcam.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
```

Resume: `--resume ./ckpts/cifar_resnet18_last.pt`.

## Как читать графики

- `cnn_probes.png` / `cnn_mismatch.png` — как на ViT: кружки = дневник, квадраты = ручка.
- `cnn_patch.png` — `all` должен быть сильным sanity (подмена всей карты). GAP — отдельная горизонталь.
- `cnn_ablate_vs_patch.png` — **H4**: расхождение линий = redundancy (вырезал — сеть живёт; подменил — тоже не перенёс класс, или наоборот).
- `cnn_leavitt.png` — 2×2: строки sel, столбцы mag. Leavitt: зонд яркий в hi-sel, абляция — в hi-sel+hi-mag.

## ASR (дополнение: куда бить)

Два дешёвых опыта на **уже обученном** ckpt, без train.

1. **Activation PGD** — шум в активациях (не в пикселях): GAP vs 25% object vs random vs вся карта. ASR среди картинок, которые сеть сначала угадала. Ожидание по mismatch: GAP / вся карта ≫ object ≈ random.
2. **Pixel PGD** (`ε=8/255`) + куда уехала норма сдвига активаций по слоям (не «атака на CLS», а куда сеть сама гонит порчу).

```bash
python asr.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --n 80
python plot_asr.py --json ./results/cifar_resnet_asr.json --out ./figures
```

`--n 40` быстрее. Не запускать из агента без просьбы.

## Порог |I_k|: с какого frac патч ломает класс

25% — одна точка. `all` (100%) flip=1 на каждом stage. Свип доли клеток:

```bash
python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
# energy → cifar_resnet_frac_energy.json, cnn_frac_sweep_energy.png

python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --map cam
# Grad-CAM top-frac на том же stage → ..._cam.json / cnn_frac_sweep_cam.png

python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --map energy,cam
```

Ось X = frac **шаг 0.05** (layer4 сетка 4×4: соседние frac часто тот же k). Y = patch flip. Легенда: energy object / **Grad-CAM object** / random. Порог в JSON: `threshold_flip_ge_0.5`.

**Вывод с графиков** (\(n_{\mathrm{pairs}}=40\), знак эффекта). 25% L4 CAM/energy flip ≈0.13 — не потому что «любая доля мала»: при 50% L4 energy=CAM=**1.00**, random=**0.85**. Не монета 50/50: в GAP попадают клетки **донора** (индексы с него), яркие тянут среднее; argmax смеси ≠ жребий. На L3 при 50% CAM **0.90**, energy **0.30** (хуже random 0.55) — половина карты по CAM уже почти ручка, по энергии нет. L1 наоборот: energy 0.68 > CAM 0.38. Порог flip≥0.5: CAM L3 с 0.40, energy L3 с 0.55; L4 оба с 0.35 (k=6/16). Слайд: *четверть яркого не ручка; половина L4 любой нарезки ≈ телепорт; на L3 принцип нарезки ещё важен (CAM ≫ energy).*

## Mini-SentiNet: атака = яркое на CAM?

Не патч активаций. Untargeted pixel-PGD \(\varepsilon=8/255\), 10 шагов, \(\delta\) только в маске на **входе**. Маска с Grad-CAM чистой картинки (layer4). Не полный Chou (нет уточнения маски по другим классам).

```bash
python sentinet_eval.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
# → results/cifar_resnet_sentinet.json, figures/cnn_sentinet.png
```

Прогон: acc 0.929, \(n=75\) initially-correct, 20 рефов overlay.

| маска | ASR | CAM-масса на маске после атаки | overlay-fool |
|---|---|---|---|
| CAM-high (top 25%) | **0.947** | 0.339 | 0.913 |
| CAM-low (bottom 25%) | **0.507** | **0.192** | 0.899 |
| угол \(8\times 8\) | 0.053 | 0.045 | 0.894 |
| full | 1.000 | 1.000 | 0.912 |
| clean | — | — | **0.896** |

**ASR.** Тёмное CAM, яркое нетронуто: класс ломается в **50.7%**. Яркое: 94.7% (бить легче, но не обязательно). Угол 5.3% — слабый патч, не контрпример. Full 100% — бюджет без маски ломает всех.

**Карта после удара.** CAM-high: на маске **33.9%** массы; CAM-low: **19.2%**. Фильтр «вырежи яркое» вырезал бы объект, не perturbation.

**Overlay.** \(\approx 0.90\) у всех, включая чистых. На CIFAR кроп объекта сам меняет класс; метрика не детектор. Не писать «опровергли Chou на ImageNet».

Связь с A/B: тот же тезис, другой глагол. Не склеивать patch flip 0.13 и этот ASR 0.51. Подробности в докладе: `../causal_neq_vit/README.md`, слайд 9e.

## Grad-CAM (контроль, в докладе слайд 9b)

JSON: `results/cifar_resnet_gradcam.json`. CAM к предсказанному классу, top-25% клеток. Jaccard с energy: L1–L3 \(\approx 0.21\), L4 \(0.74\).

| | зонд | патч flip | абляция changed |
|---|---|---|---|
| CAM L4 | 0.93 | 0.13 | 0.01 |
| energy L4 | 0.94 | 0.13 | 0 |
| CAM L1 | 0.37 | 0.03 | 0.20 |
| GAP патч / zero | | 1.00 | 0.85 |

Тезис: Grad-CAM не карта каузальности **класса** (патч \(\neq\) GAP). Рано zero чуть больнее random. Не XAI-опровержение.

Карта \(I_k\) на одной картинке по слоям (object / background / random + стрелки):

```bash
python viz_regions.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --index 12
# → figures/cnn_regions.png
```
