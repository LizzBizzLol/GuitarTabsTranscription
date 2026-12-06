# GOAT: архитектуры pointwise и Mamba

По фактическому коду завершённого опыта, без нового обучения

## 1. Общая схема: что сравнивается

![Общий замороженный encoder создаёт покадровый кэш. D=1024 для TabCNNBaseline, 256 для FullFrequencyUNet, 1792 для TruncatedFrequencyUNet. Головы и их адаптеры обучаются независимо; веса и BN encoder заморожены, его Dropout выключен.](figures/01_overview.png)

Источник: core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json

## 2. Pointwise: каждый кадр отдельно

![Pointwise: y[t]=f(z[t]); соседние кадры не участвуют. В код подаётся T65 ради общего batch/crop-процесса, но это не создаёт смешивания по времени. Dropout выключен при eval. Шесть классификаторов предсказывают струны 1–6; sigmoid и обратной подачи прогнозов нет.](D:/DATA/GuitarTabsTranscription/reports/goat_architecture_20261025/figures/02_pointwise.png)

Источник: core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json

## 3. Mamba: два направления по два блока

![Каждая ветвь имеет собственные веса и два residual-блока. Обратная ветвь читает перевёрнутое время и разворачивается обратно перед concat. Поэтому выход для t учитывает прошлое и будущее внутри окна. Это offline bidirectional-схема, не потоковая Mamba и не четыре последовательных блока одной ветви.](figures/03_bidirectional.png)

Источник: core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json

## 4. Что находится внутри Mamba-блока

![Один блок сохраняет 128 признаков. Внутреннее расширение 256 не равно размеру выхода; 512 - две ветви x/z вместе. SSM state16 - состояние на внутренний канал. Здесь Δ, B, C - параметры SSM, а не размеры тензора. Reference/CUDA Graphs не меняют архитектуру; это не предобученная языковая модель.](figures/04_mamba_block.png)

Источник: core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json

## 5. Окно, маски и форма выхода

![Срез 17 targets указан для T33; для T65 он [24:41]. Соседние блоки покрывают targets без повторов. Pointwise использует ту же схему targets, но каждый выход зависит только от своего z[t]. T1-контроль сбрасывает состояние на каждом target. Маски относятся к цели, не являются входом модели.](D:/DATA/GuitarTabsTranscription/reports/goat_architecture_20261025/figures/05_windows.png)

Источник: core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json
