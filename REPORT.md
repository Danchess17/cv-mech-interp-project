# Decode ≠ causal в компьютерном зрении

Ишханян Даниэль Артурович, М05-511б

Технический отчёт по исследованию на TinyViT и ResNet-18 (CIFAR-10). Веса после обучения не меняются: сравниваются линейный зонд и activation patching на одних и тех же кусках активаций.

---

## Актуальность

В механистической интерпретации нейронных сетей почти всегда задают один и тот же практический вопрос: *где в модели лежит класс?* Ответ чаще всего ищут линейным зондом. На промежуточный слой ставят маленькую линейную голову, смотрят точность, и если она высокая, делают вывод, что сеть «уже знает» метку в этом месте и, чуть менее явно, что именно этим местом она пользуется. В компьютерном зрении ту же роль играют теплокарты: Grad-CAM, энергия активаций, внимание CLS. Яркий регион читают как объект, которым сеть ставит решение, и дальше по этой карте режут признаки, вешают детектор атаки или выбирают, куда бить.

Так устроена не только академическая XAI. Есть линия работ, в которых saliency буквально становится поверхностью защиты. SentiNet вырезает яркий Grad-CAM и проверяет, универсален ли кроп как триггер. На ViT режут внимание и норму токена, если патч «ворует» attention. Есть adversarial training и маски, которые гонят бюджет туда, где карта ярче, или наоборот закрывают non-salient. Ставка общая и редко проговаривается вслух: *то, что хорошо читается или хорошо светится, и есть то, чем модель решает и где её ломать или чинить.*

Проблема в том, что это две разные импликации. То, что из вектора \(z\) линейно угадывается класс, означает только присутствие информации. То, что модель ставит \(\arg\max\) именно этим куском, проверяется иначе: вмешательством в активации при замороженных весах. Если эти две карты не совпадают, аудит по зонду может честно найти «дневник» и промахнуться мимо ручки, а щит по Grad-CAM — вычистить морду на теплокарте и оставить горлышко головы нетронутым.

Для AI Safety это не схоластический спор про объяснения. Если карта важности врёт как карта угроз, ложный смысл получают и атака, и защита: чинят не то место, мониторят не тот сигнал, тратят бюджет не на тот срез. На больших моделях это дорого проверять; на маленьких CIFAR-сетях, которые влезают в 4 ГБ, протокол можно прогнать честно и посмотреть, жив ли разрыв на обычной классификации, а не только на syntetic counting.

---

## Мотивация

Прямой предшественник постановки — Huang и Chang, *Causality ≠ Decodability*. На counting-ViT они показали, что декодируемость и каузальность расходятся: объектные токены в середине могут переворачивать счёт при слабом зонде, а CLS читается рано, но каузален только в конце. Это важный результат, но он получен на задаче подсчёта объектов с известной маской клетки. Остаётся открытым, повторяется ли та же картина на CIFAR-классификации, где «объект» уже не манифест, а прокси (внимание CLS, энергия, Grad-CAM), и на свёртках, где нет CLS, а есть GAP.

Параллельно другая линия говорит, что зонд вообще не доказательство использования. Alain и Bengio ввели линейные зонды как инструмент «что знает слой». Elazar et al. стирали то, что читает зонд, и смотрели, жив ли выход. Hayne et al. и Leavitt & Morcos на каналах CNN сравнивали селективность с абляцией: зонд любит селективные юниты, а выключение бьёт по пересечению селективности и силы. Абляцию нельзя путать с патчем: обнулить клетку и подставить клетку донора — разные глаголы. Adebayo et al. отдельно показали, что saliency может не зависеть от модели; Grad-CAM при этом остаётся стандартной теплокартой для CNN, а для внимания на ViT естественнее карты вроде Chefer GAE, а не \(\alpha_k\) из Selvaraju.

Мотивация этой работы уже: не предложить новый щит и не закрыть бэкдоры, а проверить на двух архитектурах одно утверждение, которым на практике пользуются. Если из куска активаций класс читается, следует ли из этого, что подмена этого куска меняет ответ сети? Если нет — линейный зонд и Grad-CAM нельзя без каузального теста брать как карту ручки класса. Второй, более узкий вопрос: не является ли низкий flip на «объекте» артефактом слишком маленькой доли клеток (4 патча, 25% карты). Это проверяется свипом доли подмены.

В отчёт вошли только опыты, которые отвечают на эти два вопроса: зонд против патча по энергии и вниманию, тот же протокол по Grad-CAM, свип доли. Другие прогоны (zero-shot CLIP, PGD по активациям, mini-SentiNet, SAE) делались в ходе исследования; в финальную постановку они не вошли, потому что либо дублируют TinyViT, либо отвечают на другой глагол («сбить кляксой», а не «подменить класс»). Литература по ним всё равно указана в конце: без неё исследование не ставилось.

---

## Модели и обозначения

Данные — CIFAR-10, десять классов, вход \(3\times 32\times 32\). TinyViT работает с ресайзом \(64\times 64\), патч \(8\times 8\), то есть 64 патч-токена плюс CLS. Сети после обучения заморожены. Accuracy самого классификатора и accuracy зонда — разные числа: первое говорит, угадала ли \(f\), второе — угадал ли линейный классификатор по куску активаций.

ResNet-18 без ImageNet-весов, обученный на CIFAR, даёт acc \(\approx 0.929\). После stage \(\ell\) карта \(a^\ell\in\mathbb{R}^{C_\ell\times H_\ell\times W_\ell}\): layer1 \(64\times 32\times 32\), …, layer4 \(512\times 4\times 4\). Голова видит только GAP

\[
g(x)=\frac{1}{HW}\sum_p a^{\mathrm{layer4}}_{:,p}\in\mathbb{R}^{512},\qquad f(x)=W_{\mathrm{fc}}\,g(x).
\]

TinyViT, 12 блоков, \(d=192\), acc \(\approx 0.776\). После блока \(\ell\) поток \(h^\ell\in\mathbb{R}^{65\times 192}\), индекс 0 — CLS. Голова

\[
f(x)=W_{\mathrm{head}}\,\mathrm{LN}(h^{12}_0).
\]

Кусок \(k\in\{\mathrm{CLS/GAP},\ \mathrm{object},\ \mathrm{bg},\ \mathrm{random},\ \mathrm{all}\}\) — набор индексов \(I_k(x)\) в этом тензоре, не отдельная модель. На ViT object — top-4 патча по вниманию CLS к патчам на **последнем** слое; background — bottom-4 той же карты; random — четыре случайных патча. На CNN object — top-25% пространственных клеток по энергии \(E_p=\frac{1}{C}\sum_c |a_{c,p}|\) на данном stage; background — нижние 25%; random — столько же клеток наугад; GAP и `all` — вся карта (для GAP — пул по всем клеткам layer4). Это прокси «морды», не маска кота из манифеста.

Вектор для зонда \(z_k^\ell(x)\) — CLS / GAP или среднее активаций по \(I_k\). Линейный зонд \(Wz+b\) учится на train CIFAR с кросс-энтропией по логитам, сеть \(f\) не трогают. Метрика декодируемости:

\[
\mathrm{Acc}_k^\ell=\frac{1}{N_{\mathrm{test}}}\sum_i\mathbf{1}\{\arg\max_c(Wz_k^\ell(x_i)+b)_c=y_i\}.
\]

Каузальность — activation patching. Донор \(x_s\) и хозяин \(x_t\), \(y_s\neq y_t\). На слое \(\ell\) в прогоне хозяина активации по индексам \(I_k\) копируются с донора, хвост сети без изменений. Flip — доля пар, где \(\arg\max\) стал как у донора:

\[
\mathrm{flip}_k^\ell=\frac{1}{n_{\mathrm{pairs}}}\sum\mathbf{1}\{\arg\max\tilde f_{\ell,k}(x_t\leftarrow x_s)=\arg\max f(x_s)\}.
\]

В основных прогонах \(n_{\mathrm{pairs}}=40\): это знак эффекта, не оценка с ImageNet-ошибкой. Sanity: подмена всей карты / всего CLS на последнем слое должна давать flip \(=1\). Иначе сломан код, а не гипотеза.

Grad-CAM на CNN к предсказанному классу \(\hat y\): вес канала — средний пространственный градиент логита, карта \(L=\mathrm{ReLU}(\sum_c\alpha_c a_c)\). В опыте B object/background берутся как top/bottom 25% этой карты, а не энергии.

---

## Запуск и что должно появиться

От корня репозитория `ai-safety`. CIFAR — каталог `data/` (из подпакетов `--cifar-dir ../data`). Обучение и `analyze` — на GPU. После `analyze` смотреть JSON: `probes` — Acc зонда, `causal` / `patch` — `flip` патча. Кружок на mismatch-графике = зонд, квадрат = flip.

### TinyViT

```bash
cd causal_neq_vit
python train.py --task cifar --epochs 20 --out-dir ./ckpts --cifar-dir ../data
python analyze.py --task cifar --ckpt ./ckpts/cifar_vit.pt --cifar-dir ../data --n-pairs 40 --ik attn
python plot_results.py --json ./results/cifar_analysis_attn.json --out ./figures
python viz_regions.py --ckpt ./ckpts/cifar_vit.pt --cifar-dir ../data --index 12 --ik attn
```

Появится `results/cifar_analysis_attn.json` (если гнать без `--ik`, как в уже лежащем прогоне — `cifar_analysis.json`) и `figures/cifar_attn_mismatch.png` (без `ik` в JSON — `cifar_mismatch.png`). Кусок JSON, слои 1…12:

```json
{
  "task": "cifar",
  "n_pairs": 40,
  "object_definition": "top-k CLS-attention patches at last layer",
  "probes": {
    "cls":    [0.378, 0.442, 0.495, 0.556, 0.579, 0.614, 0.643, 0.656, 0.684, 0.705, 0.722, 0.745],
    "object": [0.373, 0.434, 0.497, 0.511, 0.515, 0.545, 0.556, 0.577, 0.575, 0.611, 0.600, 0.609],
    "background": [0.313, 0.386, 0.455, 0.493, 0.477, 0.475, 0.496, 0.506, 0.546, 0.548, 0.561, 0.580],
    "random": [0.340, 0.424, 0.472, 0.499, 0.508, 0.539, 0.557, 0.560, 0.586, 0.603, 0.604, 0.635]
  },
  "causal": {
    "cls":    [{"flip": 0.05}, {"flip": 0.075}, {"flip": 0.10}, {"flip": 0.05}, {"flip": 0.10}, {"flip": 0.125},
               {"flip": 0.30}, {"flip": 0.30}, {"flip": 0.80}, {"flip": 1.00}, {"flip": 1.00}, {"flip": 1.00}],
    "object": [{"flip": 0.05}, "...слои 2–11 ≈ 0.025–0.05...", {"flip": 0.05}]
  }
}
```

У `background` и `random` в `causal` flip тоже \(\approx 0.05\) на всех слоях.

| \(k\) | зонд, слой 12 | flip, слой 12 | flip, слои 1–8 |
|---|---|---|---|
| CLS | 0.745 | **1.00** (с слоя 10) | \(\le 0.30\) |
| object | 0.609 | 0.05 | \(\approx 0.05\) |
| background | 0.580 | 0.05 | \(\approx 0.05\) |
| random | 0.635 | 0.05 | \(\approx 0.05\) |

Chance 0.10. Зонд выше chance везде к концу; патч object/bg/random не переключает класс; CLS становится ручкой только поздно.

### ResNet-18, энергия (опыт A)

```bash
cd causal_neq_cnn
python train.py --cifar-dir ../data --out-dir ./ckpts --epochs 100
python analyze.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --out ./results --n-pairs 40
python plot_results.py --json ./results/cifar_resnet_analysis.json --out ./figures
python viz_regions.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --index 12
```

Появится `results/cifar_resnet_analysis.json` (`acc` модели 0.929) и `figures/cnn_mismatch.png` (ещё `cnn_probes.png`, `cnn_patch.png`). Фрагмент:

```json
{
  "acc": 0.929,
  "frac": 0.25,
  "n_pairs": 40,
  "probes": {
    "gap_pool": {"layer1": 0.363, "layer2": 0.575, "layer3": 0.825, "layer4": 0.932, "gap": 0.936},
    "object":   {"layer1": 0.361, "layer2": 0.546, "layer3": 0.809, "layer4": 0.937},
    "background": {"layer1": 0.346, "layer2": 0.521, "layer3": 0.706, "layer4": 0.906},
    "random":   {"layer1": 0.348, "layer2": 0.537, "layer3": 0.768, "layer4": 0.919}
  },
  "patch": {
    "object":     {"layer4": {"flip": 0.125}},
    "background": {"layer4": {"flip": 0.025}},
    "random":     {"layer4": {"flip": 0.05}},
    "all":        {"layer1": {"flip": 1.0}, "layer4": {"flip": 1.0}},
    "gap":        {"gap": {"flip": 1.0}}
  }
}
```

Probe Acc / patch flip:

| | L1 зонд | L1 flip | L2 зонд | L2 flip | L3 зонд | L3 flip | L4 зонд | L4 flip |
|---|---|---|---|---|---|---|---|---|
| object | 0.36 | 0.025 | 0.55 | 0.025 | 0.81 | 0.00 | **0.94** | **0.13** |
| background | 0.35 | 0.025 | 0.52 | 0.00 | 0.71 | 0.13 | 0.91 | 0.03 |
| random | 0.35 | 0.00 | 0.54 | 0.03 | 0.77 | 0.05 | 0.92 | 0.05 |
| all | — | **1.00** | — | **1.00** | — | **1.00** | — | **1.00** |
| GAP | 0.36 | | 0.58 | | 0.83 | | **0.94** | **1.00** |

`all` и GAP — sanity: подмена всей карты / вектора головы даёт flip 1. Четверть яркого на L4 читается (0.94) и почти не ставит класс (0.13).

### ResNet-18, Grad-CAM (опыт B)

Тот же протокол, \(I_k\) из Grad-CAM к предсказанному классу, не из энергии.

```bash
cd causal_neq_cnn
python analyze_gradcam.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
python plot_gradcam.py --json ./results/cifar_resnet_gradcam.json --out ./figures
```

Появится `results/cifar_resnet_gradcam.json` и `figures/cnn_gradcam_mismatch.png`.

```json
{
  "ckpt_acc": 0.929,
  "frac": 0.25,
  "n_pairs": 40,
  "overlap_jaccard_energy_vs_cam": {
    "layer1": 0.20, "layer2": 0.20, "layer3": 0.20, "layer4": 0.74
  },
  "probe_cam_object": {
    "layer1": 0.40, "layer2": 0.66, "layer3": 0.89, "layer4": 0.93
  },
  "patch": {
    "cam_object": {"layer4": {"flip": 0.125}},
    "cam_background": {"layer4": {"flip": 0.025}}
  }
}
```

| | зонд CAM-object | flip CAM-object | Jaccard с energy |
|---|---|---|---|
| L1 | 0.40 | 0.03 | 0.20 |
| L2 | 0.66 | 0.03 | 0.20 |
| L3 | 0.89 | 0.13 | 0.20 |
| L4 | **0.93** | **0.13** | 0.74 |

Те же 0.93 / 0.13, что у энергии на L4. Карты на L4 похожи (Jaccard 0.74), рано нет; mismatch тот же.

### Свип доли подмены

```bash
cd causal_neq_cnn
python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data
python sweep_frac.py --ckpt ./ckpts/cifar_resnet18.pt --cifar-dir ../data --map cam
```

Появится `results/cifar_resnet_frac_energy.json`, `cifar_resnet_frac_cam.json` и `figures/cnn_frac_sweep_energy.png`, `cnn_frac_sweep_cam.png`. В JSON массив `by_layer[site].curves[kind][]` с полями `frac`, `k`, `flip`; порог в `threshold_flip_ge_0.5`.

Flip при **frac = 0.5** (\(n_{\mathrm{pairs}}=40\)):

| stage | Grad-CAM object | energy object | random |
|---|---|---|---|
| L1 | 0.38 | 0.68 | 0.35 |
| L2 | 0.65 | 0.40 | 0.50 |
| L3 | **0.90** | **0.30** | 0.55 |
| L4 | **1.00** | **1.00** | **0.85** |

При 25% на L4 по-прежнему \(\approx 0.13\). Порог flip \(\ge 0.5\): CAM L3 с 0.40, energy L3 с 0.55; L4 оба с 0.35 (k = 6 из 16).

---


## Литература

Работы, на которые опиралась постановка, включая линии, по которым ставились опыты, не вошедшие в финальную презентацию.

1. Alain, G., Bengio, Y. *Understanding intermediate layers using linear classifier probes.* ICLR Workshop, 2016.
2. Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B. *Sanity Checks for Saliency Maps.* NeurIPS, 2018.
3. Chefer, H., Gur, S., Wolf, L. *Transformer Interpretability Beyond Attention Visualization.* ICCV, 2021. Также: *Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers.* ICCV, 2021.
4. Chou, E., Tramèr, F., Pellegrino, G. *SentiNet: Detecting Localized Universal Attacks Against Deep Learning Systems.* IEEE SPW, 2020. arXiv:1812.00292.
5. Dhillon, G. S., Azizan, N., Papailiopoulos, D., et al. *Stochastic Activation Pruning for Robust Adversarial Defense.* ICLR, 2018. (SAP; prune с \(p\propto |h_j|\).)
6. Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR, 2021.
7. Elazar, Y., Ravfogel, S., Jacovi, A., Goldberg, Y. *Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals.* TACL, 2021.
8. Geiger, A., Lu, H., Icard, T., Potts, C. *Causal Abstractions of Neural Networks.* NeurIPS, 2021.
9. Hayne, L., Suresh, A., Jain, H., Kumar, R., Carter, R. M. *Much Easier Said Than Done: Falsifying the Causal Relevance of Linear Decoding Methods.* arXiv:2211.04367, 2022.
10. He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
11. Huang, J., Chang, K.-W. *Causality ≠ Decodability.* arXiv:2510.09794, 2025.
12. Kutluozen, N., Internò, C., Klindt, D. *Is a Linear Probe Evidence of a Linear Representation?* arXiv:2610.22655, 2026.
13. Leavitt, M. L., Morcos, A. S. *Selectivity Considered Harmful: Evaluating the Causal Impact of Class Selectivity in DNNs.* ICLR, 2021.
14. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., Vladu, A. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR, 2018.
15. Mu, N., et al. *Robust Self-Attention (RSA).* UDL, 2021. (маска внимания по \(\ell_2\)-выбросу токена.)
16. Prasanth, K. *Decodable Is Not Necessarily Used: Probe Regularization Controls the Causal Relevance of Belief-State Representations in Transformers.* NeurIPS 2026 GlobalSouthAI Workshop. Не main NeurIPS 2025.
17. Radford, A., Kim, J. W., Hallacy, C., et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML, 2021. (CLIP; zero-shot прогон был, в презентацию не вошёл.)
18. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.
19. Xiang, Z., Jiang, F., Xiong, Z., Ristenpart, T., Jia, R., Li, B. *Prompt Backdoors in Visual Prompt Learning.* arXiv:2310.07632, 2023. (FAR SentiNet, когда Grad-CAM не локализует триггер.)
20. Ye, D., Chen, C., Liu, C., Wang, H., Jiang, S. *Detection Defense Against Adversarial Attacks with Saliency Map.* arXiv:2009.02738; IJIS, 2021.
21. *Restricting the Flow: Information Bottlenecks for Attribution / token attention defenses.* ICASSP, 2023. (режут attention / норму токена на ViT.)
22. CIFS: *Channel-wise Feature Selection for Adversarial Robustness.* arXiv:2102.05311.
23. SAT: *Saliency-Aware Adversarial Training.* arXiv:2006.07828.
24. SGA: *Salient Gradient Attack / low-gradient mask.* arXiv:2209.04326.
25. GC-GOAT и Explainability-Driven Defense (MLCIPR 2025; AAAI SS 2025): маски и AT по Grad-CAM.
26. STEM, ICCAD 2025; Rect-ViT, Neural Networks 2025; Attention, Please! (TOMM): прунинг и выпрямление внимания / активаций как defense.

CIFAR-10: Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images.* 2009.
