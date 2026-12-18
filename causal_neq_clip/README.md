# Decode ≠ causal на CLIP (zero-shot CIFAR-10)

**Та же тема**, что `../causal_neq_vit` и `../causal_neq_cnn`: читается ли класс из куска активаций ≠ использует ли модель этот кусок.

Не воспроизводим целиком *From What to How* (компоненты SAE/атрибуция сотен фич) и не ECCV typographic circuits (головы, +46% robustness). Это **другие статьи**. Здесь CLIP — **третья архитектура + другая парадигма обучения** (контраст, не softmax с метками CIFAR).

Готовая модель `openai/clip-vit-base-patch32`, **без дообучения**. Голова zero-shot: \(\mathrm{logits} \propto \tilde e_{\mathrm{img}}\cdot \tilde e_{\text{a photo of a class}}\). CLS после `post_layernorm` + `visual_projection` — аналог GAP/CLS.

## Что проверяем

| ID | Вопрос |
|----|--------|
| H1 | Тот же mismatch на CLIP zero-shot CIFAR: зонд высокий на патчах, патч object не переворачивает, CLS поздно переворачивает |
| H2 | CLS каузален только в конце (как TinyViT-классификатор, не как counting) |
| H_attr | Act×Gradient \|score\| по токенам vs реальный activation patch (*From What to How*: атрибуция часто не faithful) |
| typo (дешёвый) | Надпись чужого класса на фото; патч **чистого** CLS/object/all в картинку с текстом восстанавливает объект? Не поиск lexical heads |

## Запуск (ты сам, GPU)

```bash
cd /home/daniel/sber/ai-safety/causal_neq_clip

python analyze.py --cifar-dir ../data --out ./results --n-pairs 30
python plot_results.py --json ./results/clip_analysis.json --out ./figures

python typo.py --cifar-dir ../data --n 40
python viz_regions.py --cifar-dir ../data --index 12
```

Первый прогон качает веса CLIP (~350 МБ). ViT-B/32 в fp32 должен влезть в 4 ГБ на батче 16.

`--n-pairs 12 --probe-n 400` — дым.

## Как читать

Те же графики, что у TinyViT: `clip_mismatch.png` — кружки Acc зонда, квадраты flip патча. `clip_attribution.png` — средний \|Act×Grad\| по CLS/object/bg/random на последнем слое: если CLS ярко в атрибуции, а mid-object нет — согласуется с патчем; если атрибуция хвалит object при flip≈0 — атрибуция врёт (тезис *From What to How*).

Typo JSON: `typo_wrote_wrong_class` — доля, где CLIP поверил надписи; `restore_object_class` — доля, где подмена чистых токенов вернула правильный класс.

Не запускать analyze из агента без просьбы.

## Полученные результаты (прогон)

Модель `openai/clip-vit-base-patch32`, без дообучения. JSON: `results/clip_analysis.json`, `results/clip_typo.json`. Графики: `figures/clip_*.png`.

Zero-shot CIFAR-10 на подвыборке теста: **acc ≈ 0.91**.

### Опыт A — зонд vs патч (`n_pairs=30`)

**Probe Acc** (линейный зонд по \(z_k^\ell\), chance = 0.10):

| k | слой 1 | слой 6 | слой 12 |
|---|---|---|---|
| CLS | 0.32 | 0.53 | **0.94** |
| object | 0.26 | 0.50 | **0.85** |
| background | 0.26 | 0.47 | **0.86** |
| random | 0.25 | 0.42 | **0.81** |

Класс к концу читается отовсюду, фон/random не хуже object.

**Patch flip** (подмена токенов донора → хозяин, доля «стал как донор»):

| k | слои 1–11 | слой 12 |
|---|---|---|
| CLS | **0–0.03** | **1.0** |
| object / background / random | **~0.03** | **0.03** |
| all (все токены) | **1.0** | **1.0** |

`all=1` — sanity, патч не сломан. H1: object Acc 0.85, flip ≈ 0. H2: CLS-ручка **только после 12-го блока** (ещё уже, чем TinyViT CIFAR, где с ~9-го). H3 (mid-object каузален): нет.

Полные кривые CLS-зонда: 0.32 → 0.36 → 0.39 → 0.45 → 0.52 → 0.53 → 0.65 → 0.68 → 0.75 → 0.81 → 0.91 → 0.94.

### Act×Grad на последнем слое

Среднее \|activation × ∇logit\|: CLS ≈ 0.0015, object/bg/random = **0**. Это почти тавтология: после последнего блока логит zero-shot считается **только из CLS**, градиент до патчей не доходит. Не доказательство *From What to How* (нужны mid-слои). Согласуется с патчем слоя 12, нового не добавляет.

### Typo (дешёвая надпись, `n=40`)

На чистой картинке CLIP угадал объект во всех 40. Жёлтая надпись **чужого** класса: в **90%** CLIP предсказал написанное слово.

Патч токенов **чистой** картинки в картинку с текстом, только последний слой:

| что вернули с чистой | доля восстановления объекта |
|---|---|
| CLS | **1.00** |
| object (top-k внимания) | **0.10** |
| all токены | **1.00** |

Typographic ломает то, что осело в последнем CLS. Лечение object-патчей на этом слое почти бесполезно (как flip≈0 в опыте A). Это не ECCV-защита головами и не «мы закрыли CLIP»: на инференсе чистой картинки нет. Слайд: атака едет в то же горлышко, что и патч класса.

### Вывод для проекта

Третья точка того же тезиса (не новая механика): разрыв **не** специфика TinyViT+CE. Контрастив CLIP, CIFAR zero-shot — probe высокий на любых патчах, каузальная подмена класса почти только через **последний CLS** (или все токены). Не писать «впервые нашли, что CLIP использует CLS». Писать: *тот же mismatch, значит тезис не артефакт наших маленьких сетей.*
