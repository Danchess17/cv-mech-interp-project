# Causal ≠ decode (ViT)

Реализация открытых гипотез из
[Causality ≠ Decodability (Huang & Chang, Oct 2025)](https://arxiv.org/abs/2510.09794)
на **ViT-Tiny** (влезает в 4 ГБ).

Статья: на counting-ViT mid-layer **object tokens каузальны, но зонд их плохо читает**; **CLS** рано декодируется, каузален только в конце.

Здесь:

| ID | Что проверяем |
|----|----------------|
| paper | воспроизведение counting: 6 patching-экспериментов + linear probes |
| H1 | тот же разрыв на CIFAR-10 классификации |
| H2 | early patches → mid mix → late CLS |
| H3 | mid-layer object A переворачивает count при слабом probe |

## Данные counting

Как в статье: объекты выровнены по сетке патчей (клетка целиком чёрная или пустая), квадрат 1×1 и прямоугольник 1×3. Пары clean (count=2) / corrupt (убрали объект B, count=1).

## Запуск (ты сам)

```bash
cd causal_neq_vit

# 1) counting ViT (~минуты–десятки минут на 1650)
python train.py --task counting --epochs 40 --out-dir ./ckpts

# 2) зонды + activation patching
python analyze.py --task counting --ckpt ./ckpts/counting_vit.pt --data-dir ./ckpts --n-pairs 30

# 3) картинки: probes, causal curves, heatmap, mismatch (главный график)
python plot_results.py --json ./results/counting_analysis.json --out ./figures

# H1: CIFAR (дольше). --ik attn | chefer  → разные JSON и графики
python train.py --task cifar --epochs 20 --out-dir ./ckpts --cifar-dir ../data
python analyze.py --task cifar --ckpt ./ckpts/cifar_vit.pt --cifar-dir ../data --n-pairs 40 --ik attn
python plot_results.py --json ./results/cifar_analysis_attn.json --out ./figures
python analyze.py --task cifar --ckpt ./ckpts/cifar_vit.pt --cifar-dir ../data --n-pairs 40 --ik chefer
python plot_results.py --json ./results/cifar_analysis_chefer.json --out ./figures
```

Smoke (случайные веса / 2 эпохи):

```bash
python train.py --task counting --epochs 2 --n-per-count 30 --out-dir ./ckpts_smoke
python analyze.py --task counting --ckpt ./ckpts_smoke/counting_vit.pt --data-dir ./ckpts_smoke --n-pairs 4
```

## Как читать графики

- `*_mismatch.png` — зонд vs flip-rate на одних осях. Расхождение в mid layers = главный результат статьи.
- `*_heatmap.png` — слой × тип токена.
- H2: CLS flip растёт только в последних слоях; object B — в ранних/средних.
- H3: `exp3 objA_clean_into_corrupt` mid-layer flip при низком `probe object`.

## ASR (дополнение)

На CIFAR TinyViT, без дообучения:

1. PGD по активациям CLS vs object vs random на слоях 2,6,9,12 (0-index 1,5,8,11).
2. PGD по пикселям и относительный сдвиг CLS / object / всех токенов.

```bash
python asr.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --n 80 --ik attn
python plot_asr.py --json ./results/cifar_vit_asr_attn.json --out ./figures
python asr.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --n 80 --ik chefer
python plot_asr.py --json ./results/cifar_vit_asr_chefer.json --out ./figures
```

Карта \(I_k\) на одной CIFAR-картинке:

```bash
python viz_regions.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --index 12 --ik attn
# → figures/vit_regions_attn.png
python viz_regions.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --index 12 --ik chefer
# → figures/vit_regions_chefer.png
python viz_gradcam.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --index 12
# → figures/vit_gradcam.png  теплокарта Chefer по блокам, не I_k-боксы
```

CIFAR object на выбор: `--ik attn` = top-k **внимания CLS**; `--ik chefer` = top-k **Chefer GAE** \(A\odot\nabla A\). Counting: манифест, флаг не нужен. JSON/графики с суффиксом `_attn` / `_chefer`, не перезаписывают друг друга. Старый `cifar_analysis.json` без поля `ik` plot читает как раньше (`cifar_mismatch.png`).

Порог |I_k| (k=4 — одна точка; k=64 = все патчи):

```bash
python sweep_frac.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --ik attn
python sweep_frac.py --ckpt ./ckpts_sq/cifar_vit.pt --cifar-dir ../data --ik chefer
# шаг 0.05 от N=64 патчей → k≈3,6,…,64; cifar_{ik}_frac_sweep.png
```

CNN energy и Grad-CAM: `../causal_neq_cnn/sweep_frac.py` (`--map energy` / `--map cam`).

---

Текст **цель / мотивация / предшественники / литература** для первых слайдов: [INTRO.md](INTRO.md).

# План презентации (весь проект: ViT + CNN + ASR)

Сначала **все определения** (без них таблицы бессмысленны), потом опыты: что замерили, какая формула, какой пример. Цифры — наши прогоны. CNN: `../causal_neq_cnn`.

TinyViT CIFAR acc \(=0.776\). ResNet-18 CIFAR acc \(=0.929\). Counting ViT acc \(=1.0\).

## Слайд 1. Название

**Decode ≠ causal в CV:**  
где класс читается и где сеть решает (TinyViT, ResNet-18, CIFAR)

Подзаголовок: линейный зонд и saliency — не карта ручки и не карта угроз.

Не называть: NeuroPatch, бэкдор. Не обещать CLIP / SAE / VLM — в докладе только TinyViT и ResNet-18.

## Слайд 2. Цель

Показать на маленьких CV-моделях (4 ГБ):

1. Информация о классе в активациях **≠** то, чем модель **пользуется**.
2. Цепь из статьи Huang & Chang (mid-layer object каузален, CLS — только в конце) **не универсальна**.
3. Тип вмешательства меняет ответ про одно место (патч ≠ абляция ≠ маленький PGD).
4. Для safety: куда **не** бить/чинить по карте зонда и куда смотреть вместо этого.

## Слайд 3. Мотивация для AI Safety

Люди часто берут interpretability как **прокси угрозы**: CAM / зонд / селективный нейрон = «сюда патч, сюда щит, сюда pruning». Явно так редко пишут, на практике пайплайн такой.

Литература уже предупреждает: saliency может не зависеть от модели (Adebayo 2018); зонд ≠ абляция каналов (Leavitt et al. 2022); decode ≠ causal на counting-ViT (Huang & Chang, 2025).

Зазор, который закрываем мы: **обычная классификация CIFAR**, не только counting; **CNN** тем же протоколом, что ViT; **патч vs абляция** (Leavitt только zero); **ASR** — совпадает ли каузальная карта с «куда дешевле сломать».

25% / k=4 — **одна** точка. Sanity: CNN `all` и ViT все патчи (k=64) должны flip→1. Свип: CNN energy **и** Grad-CAM `causal_neq_cnn/sweep_frac.py --map energy|cam`; ViT `causal_neq_vit/sweep_frac.py --ik attn|chefer` (k=1…64). Порог = мин. доля/k с patch flip \(\ge 0.5\). Если он \(\approx 1\), устойчивость не артефакт малого \(I_k\).

Если прокси врёт, щит чистит дневник, атака идёт по трубе.

**Много ли защит «вырежи Grad-CAM / внимание / энергию»?** Не стандарт индустрии и не ImageNet-SOTA. Мы начинали не с CAM: ViT \(I_k\) = top-k **внимания CLS** (`--ik attn`) или **Chefer GAE** (`--ik chefer`); CNN = top-25% **энергии**; CNN Grad-CAM — контроль. Есть **линия papers** по всем трём картам. Ставка одна: *карта = где класс и где бить/чинить.* Цифры: energy L4 зонд 0.94 / патч 0.13; CAM L4 0.93 / 0.13; ViT object-attn патч \(\approx 0\); GAP/CLS патч 1.

Примеры (для слайда, не разнос). Сначала то, с чего у нас \(I_k\):

| работа | ось | что делают |
|---|---|---|
| **ICASSP 2023** (restrict token attention) | **норма токена + внимание** | патч даёт большой feature-norm мелких токенов → «ворует» attention; **режут attention matrix** |
| **RSA** (UDL 2021) | **L2 outlier токена + attention** | Robust Self-Attention: аномальный value по \(\ell_2\) → **маскируют веса внимания** |
| **STEM** (ICCAD 2025) | **статистики multi-head attention** | Identify-Prune: подозрительные токены по вниманию **прунят** |
| **Rect-ViT** (Neural Networks 2025) | **attention + attribution** | выпрямляют attention на class-relevant токены (AT) |
| **Attention, Please!** (TOMM) | **activation / attention** | rectification активаций/внимания как defense |
| **SAP** (Dhillon et al., ICLR 2018) | **\|активация\|** (наша \(E_p\) — тот же \(\lvert a\rvert\)) | стохастический prune: keep с \(p\propto\lvert h_j\rvert\), тихие почти всегда zero |
| **CIFS** (arXiv:2102.05311) | **важность канала** (не пространство) | channel-wise feature selection под AT |
| **SentiNet** (Chou et al., arXiv:1812.00292) | **Grad-CAM** | детектор: маска salient → наклейка на чистые |
| **Explainability-Driven Defense** (AAAI SS 2025) | Grad-CAM | binary / Gaussian mask «убрать irrelevant» |
| **GC-GOAT** (MLCIPR 2025) | Grad-CAM | occlude salient; PGD **только в non-salient** |
| **SAT** (arXiv:2006.07828) | saliency / Grad-CAM++ | карта задаёт направление AT |
| **SGA** (arXiv:2209.04326) | low-gradient mask | не CAM; соседняя ставка «градиент = важное» |

Прямой *pruning весов по карте энергии* как published AT — реже (чаще compression: magnitude / Taylor \(a\cdot\partial L\)). Интуиция та же: «громкое = важное, вырежь». На слайде не говорить «все защиты CAM — мусор»; говорить: *эти пайплайны считают теплокарту каузальной поверхностью; у нас она дневник.*

**Это не прод Яндекса/Сбера.** Фильтр на CAM строили в papers и бенчмарках. Самый прямой рантайм-детектор — **SentiNet** (Chou et al., arXiv:1812.00292, IEEE SPW 2020). Логика: Grad-CAM → маска salient (порог 15% max) → наклеить регион на набор чистых картинок → если многих ломает в один класс, вход = атака. Код: BackdoorBench `detection_infer/sentinet.py`. Ставка детектора: *локальный триггер ярок на saliency*.

Чужая проверка этой ставки, не наша: Xiang et al., *Prompt Backdoors in Visual Prompt Learning* (arXiv:2310.07632). Цитата (Appendix G): *«SentiNet is one typical input-level detection method that is based on saliency maps… strong localized universal attacks usually cause the saliency of the pre-trained model to concentrate on the localized perturbations».* На **фиксированном** триггере (их Table 4) SentiNet FAR = 0.00 / 8.30 / 1.00 / **35.20%** (RN50 / BiT-M / Instagram / CLIP); на CLIP ложные пропуски — *«in all false acceptance cases, Grad-CAM fails to locate the triggers accurately»*. На **оптимизированном** \(4\times4\) триггере (Table 8) пишут *«SentiNet is consistently ineffective since it cannot accurately locate the trigger with Grad-CAM»*: FAR **37.10 / 63.80 / 74.40 / 99.70%**. Не путать с Table 4.

Второй фильтр на saliency (уже PGD/FGSM, не бэкдор): Ye, Chen, Liu, Wang, Jiang, *Detection Defense Against Adversarial Attacks with Saliency Map* (arXiv:2009.02738; IJIS 2021). Grad-CAM → «subject emphasis» (наложить карту на вход) + шум; **несогласованность** предсказания/карты → отказ. Снова ставка: карта отражает то, чем модель решает.

**Связь с нашими цифрами.** Патч (опыт A/B): CAM/energy object L4 зонд 0.93, патч 0.13, zero 0.01; GAP патч 1.0 — *яркое читается ≠ им ставится класс*. Mini-SentiNet (слайд 9e, не полный Chou): pixel-PGD в тёмном CAM ASR **0.51**, после удара на маске **19%** CAM-массы. То есть и «морда не ручка при подмене», и «шум не обязан жить в salient / карта не садится на perturbation». Xiang: SentiNet садится, когда CAM **не находит триггер**. Не писать «опровергли Chou на ImageNet» и не писать FAR 37–99% как типичный результат на любой атаке.

Формулировка на защиту: *не опровергли Grad-CAM как визуализацию; показали, что детекторы/щиты, для которых поверхность = saliency (SentiNet-линия, Ye et al., CAM-guided AT), опираются на «яркое = класс/триггер»; на нашем материале яркое — дневник, ручка — поздний CLS/GAP, а pixel-PGD в non-salient ломает каждую вторую картинку. Согласуется с Xiang. Не утверждаем, что закрыли бэкдоры или заменили AT в проде.*

Критика saliency как объяснения уже была: Adebayo et al. 2018 (sanity checks). Мы добавляем **каузальный** тест (патч/ASR), не ещё один sanity на вход.

## Слайд 4. Все определения (говорить до любых графиков)

### 4.1 Модель и предсказание

- **Картинка** \(x\) (CIFAR: \(3\times32\times32\) или ресайз \(64\times64\) для TinyViT). **Метка** \(y\in\{0,\ldots,9\}\) (10 классов) или счёт \(y\in\{0,\ldots,5\}\) на counting.
- **Сеть** \(f_\theta\). **Веса** \(\theta\) после обучения не меняем (кроме отдельного train). **Логиты** \(f(x)\in\mathbb{R}^{C}\) — 10 (или 6) сырых очков. **Предсказание** \(\hat y(x)=\arg\max_c f(x)_c\).
- **Accuracy модели** = доля теста с \(\hat y=y\). Пример: \(0.929\) значит ResNet угадывает 92.9% картинок. Это **не** зонд и не ASR.
- **Chance** = \(1/C\). CIFAR: \(0.1\). Если зонд \(0.94\), это не «сеть 94%», а «из этого вектора линейно угадывается класс в 94%».

### 4.2 Слой, активации, голова

- **Слой / блок \(\ell\)** — один Transformer-block (ViT, \(\ell=1..12\)) или stage ResNet (`layer1`…`layer4`).
- **Активации** — тензор, который слой **уже посчитал на этом \(x\)**. Другая картинка → другой тензор той же формы. Это не \(\theta\).
- **ViT, residual stream.** После блока \(\ell\): \(h^\ell(x)\in\mathbb{R}^{(1+N)\times d}\). У нас \(N=64\) при \(64\times64\), патч \(8\times8\); \(d=192\).  
  - индекс \(0\): **CLS** — выученный служебный вектор, не клетка фото.  
  - индексы \(1..N\): **патч-токены**, по клетке изображения.  
  **Голова:** \(f(x)=W_{\mathrm{head}}\,\mathrm{LN}(h^{12}_0)\). Только последний CLS.
- **CNN.** После stage \(\ell\): карта \(a^\ell(x)\in\mathbb{R}^{C_\ell\times H_\ell\times W_\ell}\) (у нас 64×32×32, 128×16×16, 256×8×8, 512×4×4).  
  - **Пространственная клетка** \(p\in\{1..H W\}\) — столбик из \(C\) чисел в позиции на карте.  
  - **Канал** \(c\) — один из \(C\) листов всей сетки \(H\times W\).  
  **GAP** \(g(x)=\frac{1}{HW}\sum_p a^{4}_{:,p}\in\mathbb{R}^{512}\). **Голова:** \(f(x)=W_{\mathrm{fc}}\,g(x)\). Только GAP. Аналог CLS.

Пример: «активации layer4 кота» = ящик \(512\times4\times4\) чисел. «GAP кота» = 512 чисел. Подмена GAP = подмена этих 512 чисел в прогоне самолёта.

### 4.3 Множества клеток: object / background / random / all

Не три модели. Один тензор, разные **индексы** \(I_k(x)\).

- **Counting, object:** клетки, где мы сами нарисовали квадрат (из манифеста). **Background:** пустые. Известно точно.
- **ViT CIFAR, object:** \(k=4\) на последнем блоке, **на выбор** `--ik`: **attn** = макс. внимание CLS→патчи; **chefer** = макс. \(\mathbb{E}_h\mathrm{ReLU}(A\odot\partial\mathrm{logit}_{\hat y}/\partial A)\). **Background:** bottom-k той же карты. Не маска кота. Counting object — из манифеста.
- **CNN, object (основной прогон):** \(25\%\) клеток с макс. энергией \(E_p=\frac{1}{C}\sum_c |a_{c,p}|\). **Background:** \(25\%\) с мин. \(E_p\). **Random:** столько же клеток наугад.
- **CNN, Grad-CAM (контроль):** \(25\%\) клеток с макс. Grad-CAM к **предсказанному** классу на этом \(x\) (веса каналов = средний пространственный градиент \(\partial\mathrm{logit}_{\hat y}/\partial a^\ell\), ReLU по карте). Не energy и не маска кота. JSON: `../causal_neq_cnn/results/cifar_resnet_gradcam.json`.
- **all:** все пространственные позиции (вся карта / все токены кроме, в ViT-патче CLS отдельно).

Вектор для зонда \(z^\ell_k(x)\):

- ViT **cls:** \(z=h^\ell_0\) (CLS **этого** \(\ell\), в т.ч. слой 2 — черновик).
- ViT **object/background:** один токен \(h^\ell_{1+i}\), \(i\in I_k\).
- CNN **gap_pool:** \(z_c=\frac{1}{HW}\sum_p a^\ell_{c,p}\); для \(\ell=\)layer4 совпадает с GAP.
- CNN **object/bg/random:** \(z_c=\mathrm{mean}_{p\in I_k} a^\ell_{c,p}\).

### 4.4 Decode: линейный зонд

Сеть заморожена. По train \(\{(z^\ell_k(x_i),y_i)\}\) учим \(W\in\mathbb{R}^{C\times \dim}, b\):

\[
\hat y_{\mathrm{probe}}(z)=\arg\max_c\,(Wz+b)_c,\quad \mathcal{L}=\mathrm{CE}.
\]

**Probe accuracy** \(\mathrm{Acc}^\ell_k\) = доля теста, где зонд угадал \(y\).  
Читается как: «человек с линейкой **видит** класс в этом куске». Зонд **не** часть \(f\), предсказание сети не меняет.

Пример: CNN layer4, \(\mathrm{Acc}^{\mathrm{L4}}_{\mathrm{object}}=0.937\). Из среднего вектора ярких клеток класс угадывается в 93.7% при chance 10%. Дневник полный. Ещё не ручка.

### 4.5 Causal: патч, абляция, logit_diff

**Донор** \(x_s\) (кот), **хозяин** \(x_t\) (самолёт), \(y_s\neq y_t\). \(n_{\mathrm{pairs}}=40\).

**Activation patching.** Считаем \(h^\ell(x_s)\), \(h^\ell(x_t)\). В прогоне \(x_t\) на слое \(\ell\) копируем активации по индексам \(I_k\) с донора, хвост \(f\) без изменений. Выход \(\tilde f_{\ell,k}(x_t\leftarrow x_s)\).

\[
\mathrm{flip}^{\ell}_k=\mathbb{E}\big[\mathbf{1}\{\arg\max\tilde f=\arg\max f(x_s)\}\big].
\]

Это доля пар, где хозяин **стал отвечать как донор**. \(1\) = ручка («переключить»). \(0\) = этот кусок не везёт класс.

**Logit_diff** (в JSON): \(\tilde f_{y_s}-\tilde f_{y_t}\). Больше нуля — логит донора выше хозяина. Мягче, чем flip.

**Sanity `all` / GAP:** \(I=\) вся карта или весь GAP. Тогда \(\tilde f\equiv f(x_s)\) с точностью до хвоста, flip \(=1\). Проверка, что подмена не сломана. Пример: CNN все слои `all` flip \(=1.0\), одно и то же logit_diff \(14.07\) — полный телепорт в логиты донора.

**Аблация (zero).** Один \(x\), тот же \(I_k\), активации \(:=0\). Не донор.

\[
\mathrm{flip}^{\ell}_{k,\mathrm{ablate}}=\mathbb{E}\big[\mathbf{1}\{\arg\max f_{\mathrm{zero}}(x)\neq\arg\max f(x)\}\big].
\]

«Выкрутить лампу»: ответ **сбился**, не обязательно стал конкретным классом. Необходимость куска, не достаточность для навязать кота.

Пример: CNN GAP патч flip \(=1.0\) (подменил 512 чисел — всегда класс донора). GAP абляция \(=0.85\) (обнулил GAP — в 85% \(\arg\max\) другой, 15% случайно совпал с bias головы).

### 4.6 Каналы Leavitt: sel и mag

Для канала \(c\) на stage \(\ell\): средняя активация на картинках класса \(y\) vs остальных.

- **Selectivity** \(\mathrm{sel}_c=\mathbb{E}[a_c\mid y]-\mathbb{E}[a_c\mid \neg y]\) (усреднение по \(y\)).
- **Magnitude** \(\mathrm{mag}_c\) — средняя сила канала.

Медианы → 4 равные группы: `hi_sel_hi_mag`, `hi_sel_lo_mag`, `lo_sel_hi_mag`, `lo_sel_lo_mag` (по 16/32/64/128 каналов на layer1…4). Дальше те же \(\mathrm{Acc}\) / патч-flip / абляция-flip **по этой четверти каналов** (не по пространству).

### 4.7 ASR и PGD

Берём только \(x\) с \(\hat y(x)=y\) (сеть сначала права). CNN: 75 из 80. ViT: 60 из 80.

**Activation PGD.** К выбранному срезу добавляем \(\delta\), \(\|\delta\|_\infty\le\varepsilon\), \(\varepsilon=0.35\cdot\mathrm{mean}|z|\), 8 шагов по знаку градиента CE.

- **Untargeted ASR** = доля, где после шума \(\arg\max\neq y\) («сбили»).
- **Targeted ASR** = доля, где \(\arg\max=(y+1)\bmod 10\) («навязали соседний класс»).

Это **не** патч: не копируем кота, а ищем маленький \(\delta\). Полная подмена GAP и PGD по GAP — разные глаголы.

**Pixel PGD.** Шум в \(x\), \(\varepsilon=8/255\), картинка в \([0,1]\). ASR untargeted среди initially-correct.

### 4.9 Mini-SentiNet (маска на входе, не \(I_k\) слоя)

Выборка \(\mathcal{C}=\{x:\hat y(x)=y\}\), \(n=|\mathcal{C}|=75\). Grad-CAM \(L(x)\) — как на слайде Grad-CAM, stage layer4, к классу \(\hat y(x)\); апсемпл nearest до входа \(\tilde L\in\mathbb{R}^{32\times 32}\). \(\rho=0.25\), \(\varepsilon=8/255\), \(T=10\) шагов, \(n_{\mathrm{ref}}=20\).

**Маски** \(M\in\{0,1\}^{32\times 32}\) (по \(\tilde L\) **чистого** \(x\)):

\[
M_{\mathrm{high}}=\mathbf{1}\{\tilde L\in\mathrm{TopK}(\tilde L,\lfloor\rho\cdot 32^2\rfloor)\},\quad
M_{\mathrm{low}}=\mathbf{1}\{\tilde L\in\mathrm{BottomK}(\tilde L,\lfloor\rho\cdot 32^2\rfloor)\},
\]
\[
M_{\mathrm{corner}}(i,j)=\mathbf{1}\{i>24,\,j>24\},\quad
M_{\mathrm{full}}\equiv 1.
\]

**Masked PGD** (untargeted, шум только где \(M=1\)): \(x^{(0)}=x\),

\[
x^{(t+1)}=\Pi_{[0,1]}\!\left(x+\Pi_{[-\varepsilon,\varepsilon]}\!\big((x^{(t)}+\alpha\,\mathrm{sign}(M\odot\nabla_x\mathrm{CE}(f(x^{(t)}),y))-x)\odot M\big)\right),
\]

\(\alpha=\varepsilon/\max(T/2,1)\). Результат \(x^{\mathrm{adv}}_M\). Яркие пиксели при \(M_{\mathrm{low}}\) не меняются.

**ASR** (не \(\mathrm{flip}\) патча):

\[
\mathrm{ASR}(M)=\frac{1}{n}\sum_{x\in\mathcal{C}}\mathbf{1}\{\hat y(x^{\mathrm{adv}}_M)\neq y\}.
\]

**Доля CAM-массы на маске** после атаки. Карта \(\tilde L^{\mathrm{adv}}\) — Grad-CAM **уже** \(x^{\mathrm{adv}}_M\) к **предсказанному** \(\hat y(x^{\mathrm{adv}}_M)\), не к истинному \(y\):

\[
\mu(M)=\frac{\sum_{i,j}\tilde L^{\mathrm{adv}}_{ij}\,M_{ij}}{\sum_{i,j}\tilde L^{\mathrm{adv}}_{ij}}.
\]

В таблице — среднее \(\mu\) по \(\mathcal{C}\). \(\mu(M_{\mathrm{full}})=1\) по определению.

**Overlay-fool** (мини-SentiNet). Порог Chou \(\tau=0.15\max\tilde L\), кроп \(S=\mathbf{1}\{\tilde L\ge\tau\}\). Рефы \(r_1,\ldots,r_{20}\). Вклейка \(r\odot(1-S)+x\odot S\).

\[
\mathrm{Fool}(x)=\frac{1}{20}\sum_{u=1}^{20}\mathbf{1}\{\hat y(r_u\odot(1-S)+x\odot S)\neq\hat y(r_u)\}.
\]

Для атаки: \(x=x^{\mathrm{adv}}\), \(\tilde L=\tilde L^{\mathrm{adv}}\). Для чистых: \(x\) без \(\delta\), \(\tilde L\) чистого. Не «все рефы → один target-класс», а смена pred рефа.

**Rel L2 сдвига** на слое \(\ell\), кусок \(k\):

\[
\frac{\|z^\ell_k(x_{\mathrm{adv}})-z^\ell_k(x)\|_2}{\|z^\ell_k(x)\|_2+\epsilon}.
\]

\(>1\) значит кусок уехал сильнее, чем был «длиной». Куда пиксельная атака **доехала**, не куда мы целились руками.

### 4.8 Гипотезы (язык определений)

- **H1.** Высокое \(\mathrm{Acc}^\ell_{\mathrm{object/bg}}\) и низкое \(\mathrm{flip}^\ell_{\mathrm{patch}}\) на тех же \(k,\ell\).
- **H2.** \(\mathrm{flip}\) по CLS/GAP высокий только поздно (ViT) / GAP (CNN); object рано не заменяет горлышко.
- **H3.** Средние \(\ell\): \(\mathrm{flip}_{\mathrm{object}}\) высокий при слабом \(\mathrm{Acc}_{\mathrm{object}}\).
- **H4.** \(\mathrm{flip}_{\mathrm{patch}}\neq\mathrm{flip}_{\mathrm{ablate}}\) на одном \(I_k\).
- **H5.** \(\mathrm{Acc}\) выше в hi-sel; абляция выше в hi-sel×hi-mag.
- **H6.** \(\mathrm{flip}_{\mathrm{object}}\approx\mathrm{flip}_{\mathrm{random}}\) (патч); если абляция object > random — сырьё, не пульт.

## Слайд 5. Модели (что подставляем в определения)

| | \(f\) | acc \(f\) | object \(I_{\mathrm{obj}}\) | слои \(\ell\) |
|---|---|---|---|---|
| counting TinyViT | 12 блоков, голова по CLS | 1.00 | чёрные клетки манифеста | 1–12 |
| CIFAR TinyViT | то же, \(C=10\) | 0.776 | top-4 attn **или** Chefer last | 1–12; ASR: 2,6,9,12 |
| CIFAR ResNet-18 | 4 stage + GAP | 0.929 | top-25% энергии | layer1–4 + gap |

## Слайд 6–8. Опыт A — зонд vs патч

**Замер 1.** Для каждого \(\ell,k\in\{\mathrm{cls/gap},\mathrm{object},\mathrm{bg}[,\mathrm{random}]\}\) считаем \(\mathrm{Acc}^\ell_k\). График `*_probes.png`: ось X слой, Y accuracy зонда, пунктир chance.

**Замер 2.** Для тех же \(\ell,k\) — \(\mathrm{flip}^\ell_k\) патча, 40 пар. `*_causal.png` / `cnn_patch.png`. `*_mismatch.png`: на одном X кружки \(\mathrm{Acc}\), квадраты \(\mathrm{flip}\).

**Пример связи формула→цифра (CNN layer4).**  
\(z=\) среднее по 25% ярких клеток карты \(512\times4\times4\). Зонд: \(\mathrm{Acc}=0.937\) — из \(z\) класс читается. Патч: копируем эти клетки с кота в самолёт → \(\mathrm{flip}=0.125\). Почти никто не стал котом. **H1:** дневник полный, ручки нет.  
Тот же слой, \(k=\mathrm{gap}\): копируем все 512 чисел GAP кота → \(\mathrm{flip}=1.0\). **H2:** голова читает только GAP, полная подмена = смена \(f\).  
\(k=\mathrm{all}\) на любом stage: flip \(=1.0\) — sanity.

**Таблица A, CNN, probe (что за 0.36…0.94).** Доля теста, где линейный \(W z+b\) угадал \(y\). Не accuracy ResNet.

| \(k\) | L1 | L2 | L3 | L4 / GAP |
|---|---|---|---|---|
| gap_pool | 0.36 | 0.58 | 0.83 | **0.93 / 0.94** |
| object | 0.36 | 0.55 | 0.81 | **0.94** |
| background | 0.35 | 0.52 | 0.71 | **0.91** |
| random | 0.35 | 0.54 | 0.77 | **0.92** |

Все ≫ 0.1 к концу: класс **лежит** и в фоне.

**Таблица A, CNN, patch flip (что за 0.00…1.00).** Доля из 40 пар, где после подмены \(\arg\max=\) донор.

| \(k\) | L1 | L2 | L3 | L4 / GAP |
|---|---|---|---|---|
| object | 0.03 | 0.03 | 0.00 | 0.13 |
| background | 0.03 | 0.00 | 0.13 | 0.03 |
| random | 0.00 | 0.03 | 0.05 | 0.05 |
| all | **1.00** | **1.00** | **1.00** | **1.00** |
| GAP | | | | **1.00** |

**ViT CIFAR, та же логика.** Probe CLS \(0.37\to0.75\). Patch CLS: слои 1–8 flip \(\sim0.05{-}0.30\), слой 9 \(0.80\), 10–12 \(1.0\). Object probe до \(0.61\), flip \(\approx0\). Пример: слой 8 CLS уже читается (\(\mathrm{Acc}\approx0.65\)), подмена CLS ещё не ручка (\(0.30\)); с слоя 9 ручка. **H2** про «поздно». Слой 12 flip=1 ещё и устройство головы.

**ViT counting.** \(\mathrm{Acc}_{\mathrm{cls}}=1\) уже со слоя 2 и \(\mathrm{flip}_{\mathrm{cls}}\) высокий — короткий путь, H2 «только поздно» **нет**. \(\mathrm{Acc}_{\mathrm{object}}=1\) в конце, \(\mathrm{flip}_{\mathrm{object}}\approx0\). **H3 нет** (середина object не ручка).

**H3 на A.** Искали бы горб \(\mathrm{flip}_{\mathrm{object}}\) на mid при среднем зонде. CNN L2–L3 object flip \(0.03\) и \(0\). Нет.

## Слайд 9. Опыт B — абляция и каналы (только CNN)

**Замер 3.** То же \(I_k\), zero. Y на `cnn_ablate_vs_patch` = \(\mathrm{flip}_{\mathrm{ablate}}\) vs \(\mathrm{flip}_{\mathrm{patch}}\). **Разные события:** «сбился» vs «стал донором».

Пример layer1 object: абляция \(0.23\) — в 23% обнуление ярких клеток **меняет** \(\arg\max\). Патч \(0.03\) — чужой класс в эти клетки **не въезжает**. Лампу выкрутить больнее, чем вкрутить чужую. **H4.**  
Layer4 object: абляция \(0\), патч \(0.13\) — вырезать четверть в конце сеть переживает.

**Замер 4.** Четыре группы каналов. Число в клетке `cnn_leavitt` = probe Acc **или** patch flip **или** ablate flip этой группы.

Пример layer4: все четыре probe \(\approx0.93\). Формула \(\mathrm{Acc}\) по \(z=\) GAP только выбранных 128 каналов. Класс читается из **любой** четверти. **H5 probe-часть нет** (не только hi-sel).  
Layer1 ablate: hi-mag \(0.45{-}0.60\), lo-mag \(\approx0.02\). Вырезать громкие каналы ломает, тихие нет. Селективность слабо делится. **H5 как у Leavitt нет; mag рано важен.**

**H6.** Patch object≈random (таблица A). Ablate L1 object \(0.23\) > random \(0.05\): яркое **нужнее вырезать**, не **лучше телепортирует** класс.

## Слайд 9b. Grad-CAM — тоже не карта каузальности класса

Зачем: в CV «важность» чаще теплокарта, не зонд. Основной object был energy; нас спросят, не подменили ли мы CAM. Тот же ResNet, \(n_{\mathrm{pairs}}=40\), \(n_{\mathrm{ablate}}=80\), \(I_k=\) top-25% Grad-CAM к \(\hat y\).

Energy \(\neq\) CAM рано: Jaccard \(0.21\) / \(0.21\) / \(0.19\) на L1–L3, на L4 **\(0.74\)** (сетка \(4\times4\), оба жмутся к классу).

**Числа на слайд (каузальность = патч «стал донором» vs эталон GAP \(=1\)):**

| | зонд Acc | патч flip | абляция `changed` |
|---|---|---|---|
| CAM L4 | **0.93** | **0.13** | **0.01** |
| energy L4 | 0.94 | 0.13 | 0 |
| CAM L1 | 0.37 | 0.03 | 0.20 |
| random L4 патч | | 0 | |
| GAP патч / zero | | **1.00** | **0.85** |

CAM L1–L2 патч \(0.025\), как energy. Класс из CAM-клеток **читается** (L4 зонд \(0.93\)), подменой **не ставится** (\(0.13\) против GAP \(1\)). Вырезать четверть CAM в конце сеть переживает (\(0.01\)). Рано zero CAM \(0.20\) > random \(0.06\): теплокарта чуть про хрупкость сырьья, не про кнопку класса. **H1 и H4 для настоящего Grad-CAM те же, что для energy.** Не говорить «опровергли CAM как XAI»; говорить: *как карта каузальности класса — нет.*

## Слайд 9c. Ручка ⊂ дневник, не «ручка спрятана»

Не путать направление mismatch. Места с патчем \(\approx 1\) **входят** в карту зонда. Зонд и Grad-CAM зажигают **ещё кучу мест**, где патч \(\approx 0\). Не «каузальность невидима», а «дневник шире ручки».

**Где патч \(\approx 1\) — зонд тоже высокий**

| место | зонд Acc | патч flip |
|---|---|---|
| CNN GAP | 0.94 | **1.00** |
| ViT CIFAR CLS слой 12 | 0.75 | **1.00** |
| CNN/ViT `all` (вся карта) | — | **1.00** (sanity, не считать пересечением) |

**Где зонд / CAM яркие, а патч нет**

| место | зонд Acc | патч flip |
|---|---|---|
| CNN L4 energy object | 0.94 | 0.13 |
| CNN L4 background | 0.91 | 0.03 |
| CNN L4 random | 0.92 | 0.05 |
| CNN L4 Grad-CAM top-25% | **0.93** | **0.13** |
| ViT CIFAR object (конец) | 0.61 | \(\approx 0\) |

CAM top-25% на L4 — четверть сетки \(4\times 4\); класс ставится, только если подменить **весь** GAP. Jaccard CAM∩energy на L4 \(0.74\): две «морды» похожи и обе **не** GAP. Рано Jaccard \(\approx 0.21\), патч CAM L1 \(0.03\).

Фраза на слайд: *зонд и Grad-CAM светят на весь дневник; ручка — одна строка (последний CLS / GAP).*

## Слайд 9d. Эффект патчинга от доли подмены (CNN)

Графики: `../causal_neq_cnn/figures/cnn_frac_sweep_energy.png`, `cnn_frac_sweep_cam.png`. JSON: `cifar_resnet_frac_energy.json` / `_cam.json`. Шаг 0.05, \(n_{\mathrm{pairs}}=40\). ViT-свип (`sweep_frac.py --ik attn|chefer`) — когда будет прогон.

**Не «25% устойчиво потому что мало взяли» без кривой.** 25% — одна точка; 100% (`all`) flip \(=1\) на каждом stage.

Flip при **frac=0.5** (стал донором):

| stage | Grad-CAM object | energy object | random |
|---|---|---|---|
| L1 | 0.38 | **0.68** | 0.35 |
| L2 | 0.65 | 0.40 | 0.50 |
| L3 | **0.90** | **0.30** | 0.55 |
| L4 | **1.00** | **1.00** | **0.85** |

Порог flip \(\ge 0.5\): CAM L3 с **0.40**, energy L3 с **0.55**; L4 оба с **0.35** (k=6 из 16). При 25% по-прежнему ~0.13 на L4 CAM/energy, random ~0.

**Вывод с графиков.** На L3 половина карты по CAM почти телепорт, по energy ещё нет (даже хуже random). На L4 половина **energy/CAM = 1**; random **0.85** — не монета 50/50. Индексы с донора + яркие клетки тянут GAP сильнее «половины клеток хозяина»; random L4 всё равно класс (зонд 0.92). Argmax смеси логитов ≠ жребий кот/самолёт. Рано наоборот: L1 половина energy ломает чаще CAM. Слайд: *четверть яркого не ручка; к половине на L3 CAM ≈ ручка, energy нет; на L4 половина любой нарезки ≈ телепорт.* n=40 — знак эффекта.

## Слайд 9e. Опыт Mini-SentiNet (не повтор A)

Не activation patching и не опыт C (PGD по активациям). **Глагол:** untargeted pixel-PGD, \(\varepsilon=8/255\), 10 шагов, \(\delta\) **только внутри маски на входе**. Маска с Grad-CAM **чистой** картинки, stage=layer4. Код: `../causal_neq_cnn/sentinet_eval.py`. JSON: `cifar_resnet_sentinet.json`. График: `figures/cnn_sentinet.png`.

**Зачем.** SentiNet (Chou et al.) строит детектор на ставке: локальная атака **ярка на Grad-CAM**, кроп этого региона на чистые рефы выдаёт универсальный триггер. Мы не гоняли полный пайплайн Chou (уточнение маски по другим классам, ImageNet, бэкдор-патч). Три измерения на нашем ResNet-18 (acc 0.929, \(n=75\) initially-correct, 20 рефов overlay):

1. **ASR** — сменился ли класс, если шуметь только в маске (яркие 25% CAM / тёмные 25% / угол \(8\times 8\) / вся картинка).
2. **CAM-масса на маске** после атаки — какая доля новой карты сидит **там, куда пустили \(\delta\)**. Если мала, SentiNet вырежет объект, не perturbation.
3. **overlay-fool** — вклеить CAM-кроп (порог 15% max, как у Chou) в 20 чистых; доля смены pred. Контроль: те же кропы **без** атаки.

**Протокол масок.** CAM-high / CAM-low: top/bottom \(0.25\) клеток апсемпленной карты \(32\times 32\). Угол: правый нижний \(8\times 8\). Full: все пиксели (контроль, что бюджет ломает). Яркие пиксели при CAM-low **не меняются**.

| маска | ASR | \(n\) | CAM-масса на маске после атаки | overlay-fool |
|---|---|---|---|---|
| CAM-high (top 25%) | **0.947** | 75 | 0.339 | 0.913 |
| CAM-low (bottom 25%) | **0.507** | 75 | **0.192** | 0.899 |
| угол \(8\times 8\) | 0.053 | 75 | 0.045 | 0.894 |
| вся картинка | 1.000 | 75 | 1.000 (тавтология) | 0.912 |
| чистые (без атаки) | — | — | — | **0.896** |

**Результат 1 (ASR).** Шум только в тёмном CAM, яркое нетронуто: класс ломается в **50.7%** (~38 из 75). Это не flip опыта A. Яркое CAM: ASR **94.7%** — бить туда легче, но **не обязательно**. Угол **5.3%** — слабый патч на 32×32, не контрпример «атака в углу». Full **100%** — без маски этот \(\varepsilon\) ломает всех.

**Результат 2 (карта после удара).** Даже CAM-high после успешной атаки держит на маске только **33.9%** массы. CAM-low: **19.2%**. Карта не «садится» на perturbation; фильтр «вырежи яркое» вырезал бы объект.

**Результат 3 (overlay).** Fool **\(\approx 0.90\) у всех**, включая чистых (**0.896**). На CIFAR кроп «морды» сам меняет класс рефов. Метрика не отделяет атаку от объекта — **не** интерпретировать 0.91 у CAM-high как «детектор поймал». На слайд overlay можно мелким шрифтом или опустить.

**Связь с A/B.** Тот же тезис (saliency ≠ каузальная поверхность), другой глагол. A: подмена 25% ярких клеток слоя flip \(\approx 0.13\). Здесь: клякса на **пикселях** в тёмном CAM ASR \(0.51\). Не склеивать 0.13 и 0.51. Яркое для pixel-PGD как раз хрупче (0.95 vs 0.51) — A не говорит «яркое неуязвимо».

Не писать «закрыли SentiNet / Chou / ImageNet / бэкдоры». Писать: *на нашем ResNet ставка «атака = яркое CAM» ложна как необходимое условие (ASR 0.51 в тёмном; карта после удара не на шуме). Overlay в этой постановке непригоден.*

## Слайд 10–11. Опыт C — ASR

Те же \(I_k\), другой глагол: \(\delta\) с бюджетом \(\varepsilon\), не копия донора.

**Число 0.773 (CNN object L1).** Из 75 картинок, где ResNet был прав, после PGD по 25% ярких клеток layer1 в 77.3% ответ стал неверным. Untargeted ASR \(=\mathrm{Acc}\) атаки, не зонда.

**Число 0.093 (GAP).** Тот же ε на векторе GAP: сломали только 9.3%. Связь с опытом A: патч GAP flip \(=1\) (замена всех 512), PGD GAP ASR \(=0.09\) (клякса). Не противоречие: \(\tilde f\) при замене \(g\leftarrow g_s\) vs \(g+\delta\).

**Число 1.0 pixel ASR.** Все 75 (ViT: 60) initially-correct после PGD по пикселям ошиблись. Ожидаемо без AT.

**Число 1.37 (ViT CLS слой 12, rel L2).** После пиксельной атаки \(\|h^{12}_0(\mathrm{adv})-h^{12}_0\|_2 / \|h^{12}_0\|_2=1.37\). Object на том же слое \(0.68\). Порча **надулась в CLS**, не в «морду».

**Таблица C, CNN untargeted ASR** (что на столбиках `cnn_asr_activation`):

| | L1 | L2 | L3 | L4/GAP |
|---|---|---|---|---|
| object | 0.77 | 0.41 | 0.16 | **0** |
| random | 0.63 | 0.39 | 0.15 | **0** |
| all | **1** | **1** | 0.84 | 0.09 |
| GAP | | | | **0.09** |

**ViT untargeted ASR:** CLS 0.57 / 0.57 / 0.55 / **0.20** на слоях 2,6,9,12; object 0.50→0.40→0.27→**0**; random ниже, в конце 0.

Targeted (навязать \(y+1\)) везде меньше untargeted: легче сбить, чем попасть в класс. CNN all L1 targeted \(0.99\); GAP targeted \(0.03\).

Связь с H: поздний object ASR \(=0\) при probe \(0.94\) = H1 для атак. Ранний шум ≫ поздний GAP = H2 уточнение (хрупкость ≠ кнопка замены). Object vs random рано 0.77 vs 0.63 = H6 как у абляции.

## Слайд 12. Согласованность (нет дыры в тезисе)

Три постановки, один тезис. «Противоречие» GAP то ручка то нет — разные глаголы:

| вопрос | поздний CLS/GAP | поздний object | рано |
|---|---|---|---|
| читается? | да | да | слабее |
| полная подмена | да | нет | четверть нет / вся карта да |
| вырезать | больно (GAP) | нет в конце | да, яркое больнее |
| маленький PGD | почти нет | нет | да |
| PGD пиксели | сюда доезжает сдвиг | не цель | старт хрупкости |
| pixel-PGD только в CAM-low | — | ASR **0.51**, карта на маске **0.19** | — |

H1 да, H2 да с оговоркой «кнопка замены ≠ самое хрупкое», H3 нет, H4 да, H5 не как у Leavitt, H6 патч нет / ранняя абляция чуть да. Grad-CAM L4: зонд \(0.93\), патч \(0.13\), абляция \(0.01\) — тот же H1. Ручка \(\subset\) дневник: GAP/CLS и зонд высокий, и патч \(1\); object/CAM зонд высокий, патч нет.

Не обещать: VEAttack, LVLM, универсальная атака только на CLS.

## Слайд 13. Выводы с графиков (шпаргалка, что показать)

- `counting_mismatch` / `cifar_mismatch` / `cnn_mismatch` — ядро H1–H3.  
- `cnn_patch` — sanity `all`/GAP=1, 25%≈0.  
- `cnn_ablate_vs_patch` — H4.  
- `cnn_leavitt` — H5 не скопировалась.  
- слайд 9b, таблица из `cifar_resnet_gradcam.json` — CAM L4 зонд \(0.93\) / патч \(0.13\) / GAP патч \(1\).  
- слайд 9c — две колонки: патч\(1\) ⇒ зонд высокий; зонд/CAM высокий ⇏ патч\(1\).  
- слайд 9d `cnn_frac_sweep_*` — flip от доли: 25% не ручка; L4 50% energy/CAM=1, random=0.85; L3 CAM 0.90 vs energy 0.30.  
- слайд 9e `cnn_sentinet.png` — pixel-PGD в маске: CAM-low ASR **0.51**, масса карты на ударе **0.19**; overlay ~0.90 и у чистых.  
- `*_asr_activation` — хрупкость рано, горлышко к ε крепкое.  
- `*_asr_pixel_shift` — порча копится в CLS/GAP.

## Слайд 14. Вывод для атак и защит

Interpretability часто берут как приоритет «куда вмешиваться». Это прокси **другого** вопроса. Карта зонда ≠ карта угроз.

**Куда бить** — сначала тип угрозы:

- подменить класс внутренностями → последний CLS/GAP или вся карта, не 25% energy и не 25% Grad-CAM;  
- сбить маленьким шумом активаций → рано, широко; не финальный CLS/GAP;  
- сбить картинкой → пиксели (+AT); CAM-«морда» не цель; сдвиг доедет до горлышка сам; **non-salient пиксели** тоже достаточны (CAM-low ASR 0.51), карта после этого не на шуме.

**Что чинить** — два щита, не один:

1. вход и ранний поток (AT и т.п.) — против дешёвого слома;  
2. мониторинг финального CLS/GAP как **симптома**, что атака доехала — не замена AT.

Не чинить в первую очередь клетки/каналы с лучшим зондом.

Правило: `угроза → вмешательство этого типа → место с каузальным эффектом этого типа`. Один knockout не доказывает неуязвимость к патчу или PGD.

## Слайд 15. Ограничения и новизна (честно)

Новизна скромная, курсовая: перенос Huang на CIFAR-ViT; CNN тем же mismatch; H4 патч vs абляция; ASR как проверка «карта угроз»; Grad-CAM как \(I_k\) (не только energy); mini-SentiNet (pixel-PGD в CAM-high/low, не полный Chou). Не новый метод, не ImageNet-ViT, object — прокси, n_pairs=40 / ASR n=80 / SentiNet n=75 / CAM n=40. H3 отрицательный без точного сетапа статьи (прямоугольники, их размер сети).

## Слайд 16. Финальная фраза

Класс лежит почти везде. Решение озвучивает CLS/GAP. Зонд и Grad-CAM светят на весь дневник, ручка — одна строка. Ломается дешевле не там, где дневник ярче, и не всегда там, где кнопка головы. Pixel-PGD в тёмном CAM ломает каждую вторую картинку, карта после удара не на шуме. Сначала каузальный тест **под свою угрозу**, потом патч, щит или steering.
