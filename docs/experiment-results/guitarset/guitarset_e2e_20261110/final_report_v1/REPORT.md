# GuitarSet · Mamba со сквозным обучением



## GuitarSet · Mamba со сквозным обучением

guitarset_e2e_20261110 · 2026-11-10 17:27 +0500. 18 обучений, пять эпох каждое.

Гипотеза. Временной контекст помогает определять струну и лад на записи другого гитариста. В каждой паре сравниваем модели с одинаковыми начальными весами общих слоёв.

| Архитектура | Покадровая | Mamba | Δ Tab F1 | Пар с приростом |

| --- | --- | --- | --- | --- |

| TabCNN | 0.6927 | 0.7054 | +0.0128 | 2/3 |

| U-Net | 0.6860 | 0.7351 | +0.0491 | 3/3 |

| Truncated U-Net | 0.5786 | 0.7314 | +0.1528 | 3/3 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

Test Tab F1 усреднён по 59 записям, затем по трём seed. Tab F1 — качество определения позиции, Pitch F1 — высоты, TDR — доля совпавших позиций среди совпавших высот. Exact Match — полное совпадение кадра.

## Протокол обучения и оценка

Полностью обучаемые веса, AdamW, LR 0,0003, WD 0, FP32, seed 42/43/44. Батч 16 окон. Кросс-энтропия с весом тишины 0,1. Эпоха выбрана по Validation Tab F1, при равенстве взята ранняя.

Реестр всех 18 checkpoint закреплён до Test. Для позиции требуется точное совпадение струны, лада и кадра. Pitch сопоставляет высоты в кадре с учётом повторов одной высоты. TDR использует число совпавших высот в знаменателе. Без совпавших высот TDR отсутствует.

## Три пары архитектур

![Точка вставки Mamba и форма тензора на кадр. Покадровая модель использует Identity.](architecture.png)

Источник: goat_stage/training/e2e_model.py

Два остаточных слоя Mamba в каждом направлении. d_model=128, d_state=16, d_conv=4, expand=2, dropout=0,1.

## GuitarSet · аудио и разделение по исполнителям

| Split | Исполнители | Записей | Кадров |

| --- | --- | --- | --- |

| train | 02–05 | 238 | 454700 |

| val | 01 | 60 | 114290 |

| test | 00 | 59 | 111563 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\sequence_cache\manifest.json

Mono mic, 16 кГц, STFT 2048, шаг 256, 256 Log-Mel полос. Окно 33 кадра, 17 центральных целей, шаг 17. На границе используется ближайший кадр, дополненные цели исключены. Классы 0–24 — лады, 25 — тишина.

Fold 00 из ранее зафиксированного протокола. Карантин: 3 записей. Точные дубликаты между частями отсутствуют. Общих композиций между Train и Test: 30. Покрытие разметки Test — 100%.

## Сравнение с GOAT

| Архитектура | GOAT Validation | GuitarSet Validation | GOAT Test | GuitarSet Test |

| --- | --- | --- | --- | --- |

| TabCNN | -0.0030 | +0.0234 | +0.0376 | +0.0128 |

| U-Net | +0.0020 | +0.0572 | +0.0188 | +0.0491 |

| Truncated U-Net | +0.0146 | +0.1563 | -0.0033 | +0.1528 |

Источник: D:\DATA\GuitarTabsTranscription\goat\goat_e2e_20261109\final_report_v1\results.json

В таблице разница Mamba минус покадровый контроль. GOAT и GuitarSet различаются гитаристами, акустикой, разметкой и протоколом разделения. Сопоставим знак и величину эффекта внутри набора, абсолютные значения зависят от набора.

## TabCNN · результаты и парные разницы

| Вариант | Seed | Эпоха | Train Tab F1 | Val Tab F1 | Test Tab F1 |

| --- | --- | --- | --- | --- | --- |

| pointwise | 42 | 5 | 0.8169 | 0.6731 | 0.6907 |

| mamba | 42 | 5 | 0.8148 | 0.6794 | 0.6898 |

| pointwise | 43 | 4 | 0.8072 | 0.6732 | 0.6960 |

| mamba | 43 | 5 | 0.8169 | 0.6974 | 0.7066 |

| pointwise | 44 | 3 | 0.7941 | 0.6699 | 0.6913 |

| mamba | 44 | 5 | 0.8348 | 0.7094 | 0.7200 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

| Seed | Δ Val Tab F1 | Δ Test Tab F1 | Δ Test Pitch F1 | Δ Test TDR |

| --- | --- | --- | --- | --- |

| 42 | 0.0063 | -0.0010 | 0.0009 | -0.0034 |

| 43 | 0.0242 | 0.0106 | 0.0063 | 0.0068 |

| 44 | 0.0396 | 0.0287 | 0.0194 | 0.0151 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## TabCNN · метрики и разброс

| Split | Вариант | Tab F1 | Pitch F1 | TDR | Exact Match |

| --- | --- | --- | --- | --- | --- |

| train | pointwise | 0.806 ± 0.011 | 0.810 ± 0.011 | 0.994 ± 0.001 | 0.578 ± 0.021 |

| train | mamba | 0.822 ± 0.011 | 0.824 ± 0.011 | 0.998 ± 0.001 | 0.596 ± 0.022 |

| val | pointwise | 0.672 ± 0.002 | 0.710 ± 0.003 | 0.943 ± 0.001 | 0.411 ± 0.008 |

| val | mamba | 0.695 ± 0.015 | 0.730 ± 0.009 | 0.949 ± 0.010 | 0.445 ± 0.014 |

| test | pointwise | 0.693 ± 0.003 | 0.756 ± 0.002 | 0.911 ± 0.003 | 0.363 ± 0.004 |

| test | mamba | 0.705 ± 0.015 | 0.765 ± 0.008 | 0.917 ± 0.011 | 0.372 ± 0.016 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

Среднее и выборочное стандартное отклонение по seed. Диапазоны и знаменатели сохранены в JSON.

## TabCNN · кривые обучения

![Слева сверху — средняя потеря по обучающим батчам эпохи.](TabCNNBaseline_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## TabCNN · активации

![Фрагмент 00_BN1-129-Eb_solo_mic. Свёрточные карты усреднены по каналам.](TabCNNBaseline_activations.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TabCNNBaseline_mamba_42\examples.json

## TabCNN · Одна нота

![00_BN1-129-Eb_solo_mic · кадр 1292 · 1.088 с. Красный × обозначает ошибку.](TabCNNBaseline_simple.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TabCNNBaseline_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 0 | 12 | 0 | 0 | 0 |

| mamba | 0 | 1 | 0 | 0 | 0 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## TabCNN · Полифония

![00_BN1-129-Eb_comp_mic · кадр 170 · 1.088 с. Красный × обозначает ошибку.](TabCNNBaseline_polyphonic.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TabCNNBaseline_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 6 | 18 | 6 | 0 | 5 |

| mamba | 10 | 25 | 23 | 0 | 5 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## TabCNN · Неоднозначная позиция

![00_Rock1-90-C#_comp_mic · кадр 1751 · 1.088 с. Красный × обозначает ошибку.](TabCNNBaseline_ambiguous.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TabCNNBaseline_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 94 | 6 | 307 | 280 | 12 |

| mamba | 81 | 6 | 319 | 240 | 12 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## TabCNN · Переходы

![00_Funk1-97-C_comp_mic · кадр 1479 · 1.088 с. Красный × обозначает ошибку.](TabCNNBaseline_transitions.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TabCNNBaseline_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 24 | 49 | 101 | 30 | 28 |

| mamba | 33 | 51 | 148 | 50 | 36 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · результаты и парные разницы

| Вариант | Seed | Эпоха | Train Tab F1 | Val Tab F1 | Test Tab F1 |

| --- | --- | --- | --- | --- | --- |

| pointwise | 42 | 5 | 0.8438 | 0.6851 | 0.6886 |

| mamba | 42 | 4 | 0.8426 | 0.7259 | 0.7243 |

| pointwise | 43 | 5 | 0.8428 | 0.6874 | 0.6849 |

| mamba | 43 | 5 | 0.8843 | 0.7614 | 0.7456 |

| pointwise | 44 | 4 | 0.8234 | 0.6880 | 0.6845 |

| mamba | 44 | 4 | 0.8542 | 0.7448 | 0.7354 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

| Seed | Δ Val Tab F1 | Δ Test Tab F1 | Δ Test Pitch F1 | Δ Test TDR |

| --- | --- | --- | --- | --- |

| 42 | 0.0408 | 0.0357 | 0.0277 | 0.0165 |

| 43 | 0.0740 | 0.0607 | 0.0439 | 0.0297 |

| 44 | 0.0568 | 0.0509 | 0.0360 | 0.0250 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · метрики и разброс

| Split | Вариант | Tab F1 | Pitch F1 | TDR | Exact Match |

| --- | --- | --- | --- | --- | --- |

| train | pointwise | 0.837 ± 0.012 | 0.839 ± 0.011 | 0.997 ± 0.001 | 0.636 ± 0.025 |

| train | mamba | 0.860 ± 0.022 | 0.862 ± 0.021 | 0.998 ± 0.000 | 0.678 ± 0.042 |

| val | pointwise | 0.687 ± 0.002 | 0.727 ± 0.003 | 0.940 ± 0.003 | 0.450 ± 0.004 |

| val | mamba | 0.744 ± 0.018 | 0.772 ± 0.018 | 0.960 ± 0.002 | 0.525 ± 0.034 |

| test | pointwise | 0.686 ± 0.002 | 0.754 ± 0.003 | 0.903 ± 0.007 | 0.367 ± 0.007 |

| test | mamba | 0.735 ± 0.011 | 0.790 ± 0.011 | 0.927 ± 0.003 | 0.420 ± 0.021 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

Среднее и выборочное стандартное отклонение по seed. Диапазоны и знаменатели сохранены в JSON.

## U-Net · кривые обучения

![Слева сверху — средняя потеря по обучающим батчам эпохи.](FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · активации

![Фрагмент 00_BN1-129-Eb_solo_mic. Свёрточные карты усреднены по каналам.](FullFrequencyUNet_activations.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\FullFrequencyUNet_mamba_42\examples.json

## U-Net · Одна нота

![00_BN1-129-Eb_solo_mic · кадр 1292 · 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_simple.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\FullFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 0 | 0 | 0 | 0 | 0 |

| mamba | 0 | 1 | 0 | 0 | 0 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · Полифония

![00_BN1-129-Eb_comp_mic · кадр 170 · 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_polyphonic.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\FullFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 9 | 18 | 4 | 0 | 4 |

| mamba | 12 | 20 | 5 | 0 | 2 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · Неоднозначная позиция

![00_Rock1-90-C#_comp_mic · кадр 1751 · 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_ambiguous.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\FullFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 111 | 6 | 278 | 246 | 12 |

| mamba | 113 | 5 | 282 | 279 | 10 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## U-Net · Переходы

![00_Funk1-97-C_comp_mic · кадр 1479 · 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_transitions.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\FullFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 55 | 44 | 80 | 28 | 27 |

| mamba | 26 | 52 | 42 | 9 | 24 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · результаты и парные разницы

| Вариант | Seed | Эпоха | Train Tab F1 | Val Tab F1 | Test Tab F1 |

| --- | --- | --- | --- | --- | --- |

| pointwise | 42 | 5 | 0.6844 | 0.5932 | 0.5840 |

| mamba | 42 | 5 | 0.8538 | 0.7436 | 0.7206 |

| pointwise | 43 | 5 | 0.6656 | 0.5947 | 0.5760 |

| mamba | 43 | 5 | 0.8525 | 0.7531 | 0.7412 |

| pointwise | 44 | 5 | 0.6877 | 0.5936 | 0.5757 |

| mamba | 44 | 4 | 0.8410 | 0.7538 | 0.7323 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

| Seed | Δ Val Tab F1 | Δ Test Tab F1 | Δ Test Pitch F1 | Δ Test TDR |

| --- | --- | --- | --- | --- |

| 42 | 0.1503 | 0.1366 | 0.1134 | 0.0481 |

| 43 | 0.1584 | 0.1652 | 0.1354 | 0.0585 |

| 44 | 0.1602 | 0.1566 | 0.1231 | 0.0656 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · метрики и разброс

| Split | Вариант | Tab F1 | Pitch F1 | TDR | Exact Match |

| --- | --- | --- | --- | --- | --- |

| train | pointwise | 0.679 ± 0.012 | 0.699 ± 0.014 | 0.971 ± 0.002 | 0.386 ± 0.026 |

| train | mamba | 0.849 ± 0.007 | 0.852 ± 0.006 | 0.997 ± 0.001 | 0.648 ± 0.008 |

| val | pointwise | 0.594 ± 0.001 | 0.647 ± 0.009 | 0.911 ± 0.014 | 0.312 ± 0.021 |

| val | mamba | 0.750 ± 0.006 | 0.776 ± 0.004 | 0.964 ± 0.002 | 0.524 ± 0.006 |

| test | pointwise | 0.579 ± 0.005 | 0.662 ± 0.005 | 0.869 ± 0.004 | 0.237 ± 0.017 |

| test | mamba | 0.731 ± 0.010 | 0.786 ± 0.006 | 0.926 ± 0.008 | 0.409 ± 0.008 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

Среднее и выборочное стандартное отклонение по seed. Диапазоны и знаменатели сохранены в JSON.

## Truncated U-Net · кривые обучения

![Слева сверху — средняя потеря по обучающим батчам эпохи.](TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · активации

![Фрагмент 00_BN1-129-Eb_solo_mic. Свёрточные карты усреднены по каналам.](TruncatedFrequencyUNet_activations.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TruncatedFrequencyUNet_mamba_42\examples.json

## Truncated U-Net · Одна нота

![00_BN1-129-Eb_solo_mic · кадр 1292 · 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_simple.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TruncatedFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 0 | 0 | 0 | 0 | 0 |

| mamba | 0 | 5 | 0 | 0 | 0 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · Полифония

![00_BN1-129-Eb_comp_mic · кадр 170 · 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_polyphonic.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TruncatedFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 27 | 59 | 31 | 15 | 7 |

| mamba | 5 | 15 | 0 | 0 | 5 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · Неоднозначная позиция

![00_Rock1-90-C#_comp_mic · кадр 1751 · 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_ambiguous.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TruncatedFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 63 | 6 | 318 | 267 | 12 |

| mamba | 118 | 5 | 233 | 192 | 9 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Truncated U-Net · Переходы

![00_Funk1-97-C_comp_mic · кадр 1479 · 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_transitions.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\evaluation\TruncatedFrequencyUNet_mamba_42\examples.json

| Вариант | Пропуски | Ложные ноты | Неверный лад | Pitch без позиции | Ошибки перехода |

| --- | --- | --- | --- | --- | --- |

| pointwise | 34 | 71 | 123 | 28 | 32 |

| mamba | 26 | 41 | 91 | 6 | 23 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

## Параметры и вычислительная стоимость

| Архитектура | Вариант | Параметры | Среднее, ч | Пик VRAM, ГиБ |

| --- | --- | --- | --- | --- |

| TabCNN | pointwise | 2587548 | 0.14 | 1.07 |

| TabCNN | mamba | 9362716 | 0.23 | 2.42 |

| U-Net | pointwise | 1492764 | 0.21 | 0.57 |

| U-Net | mamba | 3537052 | 0.28 | 1.97 |

| Truncated U-Net | pointwise | 311196 | 0.11 | 0.35 |

| Truncated U-Net | mamba | 3932444 | 0.18 | 1.65 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_e2e_20261110\final_registry.json

Пилоты, обучение и оценка: 4.18 GPU-ч. Прогноз с запасом: 7.98 ч. Все параметры обучаемые.

## Интерпретация и следующий эксперимент

Проверен один отложенный гитарист. Три seed измеряют вариативность обучения, а не перенос на трёх разных людей. Повторяемые композиции также ограничивают вывод.

Mamba добавляет параметры. Для изоляции эффекта времени нужен покадровый контроль сравнимой ёмкости. Для проверки переносимости нужен тот же протокол на остальных исполнителях. Сопоставлять парные результаты по гитаристам.

Если разница Pitch F1 и Tab F1 сохраняется, отдельно проверить ошибку выбора позиции на неоднозначных высотах. Улучшение TDR следует проверять вместе с Tab F1 и Pitch F1.

## Источники и воспроизводимость

GuitarSet prepared_precision_v2 и guitarset_performer_v1, fold 00. Индекс SHA-256, метрики, парные различия по записям и ошибки фрагментов включены в results.json.

Wiggins & Kim, ISMIR 2019, §4.1 и §4.3. https://archives.ismir.net/ismir2019/paper/000033.pdf
