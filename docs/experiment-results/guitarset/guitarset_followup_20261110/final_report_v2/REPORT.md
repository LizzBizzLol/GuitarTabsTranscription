# GuitarSet и GOAT · перенос, временной контекст и выбор позиции



## GuitarSet и GOAT · перенос, временной контекст и выбор позиции

guitarset_followup_20261110 · 2026-11-11T18:13:08+05:00. Подтверждено 75 из 75 обучений и столько же итоговых оценок.

Завершённые фолды переноса: 5 из 5. Активный расход 19.06 GPU-ч.

Цель — проверить эффект Mamba на других гитаристах, отделить вклад временного контекста и улучшить выбор позиции при правильно распознанной высоте.

Все зарегистрированные серии завершены.

| Архитектура | Покадровая | Mamba | Δ Tab F1 | Пар с приростом |

| --- | --- | --- | --- | --- |

| U-Net | 0.6838 | 0.7335 | +0.0497 | 15/15 |

| Truncated U-Net | 0.5749 | 0.7340 | +0.1592 | 15/15 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\compute_complete.json

## Методика и словарь

Пять эпох. AdamW, LR 0,0003, WD 0, FP32, батч 16 окон, seed 42/43/44. Начальные общие веса и порядок батчей совпадают. Checkpoint выбран по Validation Tab F1, ранняя эпоха при равенстве. Test открыт после реестра каждой полной серии фолда.

Tab F1 сравнивает струну и лад в кадре. Pitch F1 сравнивает высоты в кадре с учётом кратности. TDR — доля точных позиций среди совпавших высот. Exact Match требует совпадения всех струн кадра.

## Исходные архитектуры и контрольные ветви

![В исследовании повторно обучались две архитектуры U-Net. TabCNN показана для контекста предыдущего этапа.](architecture.png)

Источник: goat_stage/training/e2e_model.py

В контрольных ветвях общий каркас Mamba сохранён. Покадровая MLP имеет ширину 453. Временная свёртка использует ядра 5 и 15 с дилатацией 1 и 2, затем MLP шириной 450 и 445. Поле зрения — 33 кадра.

## Разбиение по исполнителям

GuitarSet mono mic, 16 кГц, STFT 2048, шаг 256, 256 Log-Mel полос. Вход — 33 кадра, выход — 17 центральных кадров по 6 струн и 26 классов. Лады 0–24, тишина 25. Дополненные цели исключены.

GuitarSet: 357 записей, три записи в карантине, покрытие разметки Test 100%. Для каждого фолда отдельный Test-гитарист и 30 общих композиций между Train и Test. GOAT Validation использует только позиции с известными метками.

## Перенос на других гитаристов

| Модель / фолд | Δ Tab F1 | Δ Pitch F1 | Δ TDR | Δ Exact Match |

| --- | --- | --- | --- | --- |

| U-Net · 01 | +0.0706 | +0.0622 | +0.0164 | +0.1184 |

| U-Net · 02 | +0.0194 | +0.0228 | -0.0034 | +0.0370 |

| U-Net · 03 | +0.0685 | +0.0552 | +0.0224 | +0.0929 |

| U-Net · 04 | +0.0413 | +0.0335 | +0.0132 | +0.0606 |

| U-Net · 05 | +0.0489 | +0.0448 | +0.0102 | +0.0719 |

| U-Net · 00, исторический | +0.0491 | +0.0359 | +0.0237 | +0.0529 |

| Truncated U-Net · 01 | +0.1564 | +0.1346 | +0.0458 | +0.1950 |

| Truncated U-Net · 02 | +0.1585 | +0.1425 | +0.0330 | +0.2117 |

| Truncated U-Net · 03 | +0.1820 | +0.1526 | +0.0612 | +0.2015 |

| Truncated U-Net · 04 | +0.1421 | +0.1145 | +0.0491 | +0.1414 |

| Truncated U-Net · 05 | +0.1567 | +0.1374 | +0.0477 | +0.1591 |

| Truncated U-Net · 00, исторический | +0.1528 | +0.1240 | +0.0574 | +0.1713 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\compute_complete.json

В каждом фолде разница Mamba минус покадровая, усреднённая по seed. Фолд 00 показан отдельно.

## U-Net · парные разницы по seed

| Фолд / seed | Tab F1 | Pitch F1 | TDR | Exact Match | TDR · несколько позиций |

| --- | --- | --- | --- | --- | --- |

| 01 / 42 | +0.0746 | +0.0667 | +0.0160 | +0.1292 | +0.0125 |

| 01 / 43 | +0.0757 | +0.0685 | +0.0152 | +0.1257 | +0.0121 |

| 01 / 44 | +0.0614 | +0.0513 | +0.0181 | +0.1003 | +0.0152 |

| 02 / 42 | +0.0308 | +0.0329 | -0.0010 | +0.0539 | +0.0026 |

| 02 / 43 | +0.0255 | +0.0320 | -0.0067 | +0.0541 | -0.0056 |

| 02 / 44 | +0.0020 | +0.0035 | -0.0025 | +0.0030 | +0.0009 |

| 03 / 42 | +0.0561 | +0.0412 | +0.0234 | +0.0667 | +0.0243 |

| 03 / 43 | +0.0833 | +0.0705 | +0.0231 | +0.1287 | +0.0229 |

| 03 / 44 | +0.0660 | +0.0538 | +0.0206 | +0.0835 | +0.0208 |

| 04 / 42 | +0.0487 | +0.0451 | +0.0091 | +0.0806 | +0.0093 |

| 04 / 43 | +0.0318 | +0.0194 | +0.0180 | +0.0379 | +0.0139 |

| 04 / 44 | +0.0434 | +0.0359 | +0.0126 | +0.0631 | +0.0113 |

| 05 / 42 | +0.0405 | +0.0264 | +0.0221 | +0.0342 | +0.0154 |

| 05 / 43 | +0.0401 | +0.0447 | -0.0018 | +0.0732 | +0.0031 |

| 05 / 44 | +0.0661 | +0.0633 | +0.0103 | +0.1083 | +0.0081 |

| Среднее по гитаристам | +0.0497 | +0.0437 | +0.0118 | +0.0762 | +0.0111 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\compute_complete.json

## Truncated U-Net · парные разницы по seed

| Фолд / seed | Tab F1 | Pitch F1 | TDR | Exact Match | TDR · несколько позиций |

| --- | --- | --- | --- | --- | --- |

| 01 / 42 | +0.1688 | +0.1535 | +0.0365 | +0.2211 | +0.0299 |

| 01 / 43 | +0.1629 | +0.1377 | +0.0510 | +0.2049 | +0.0409 |

| 01 / 44 | +0.1376 | +0.1126 | +0.0499 | +0.1590 | +0.0413 |

| 02 / 42 | +0.1934 | +0.1785 | +0.0337 | +0.2684 | +0.0404 |

| 02 / 43 | +0.1501 | +0.1355 | +0.0298 | +0.1900 | +0.0347 |

| 02 / 44 | +0.1321 | +0.1133 | +0.0355 | +0.1768 | +0.0460 |

| 03 / 42 | +0.1694 | +0.1278 | +0.0781 | +0.1584 | +0.0753 |

| 03 / 43 | +0.1939 | +0.1748 | +0.0475 | +0.2433 | +0.0517 |

| 03 / 44 | +0.1825 | +0.1552 | +0.0580 | +0.2028 | +0.0596 |

| 04 / 42 | +0.1159 | +0.0909 | +0.0439 | +0.1109 | +0.0361 |

| 04 / 43 | +0.1516 | +0.1173 | +0.0581 | +0.1396 | +0.0487 |

| 04 / 44 | +0.1590 | +0.1354 | +0.0453 | +0.1737 | +0.0407 |

| 05 / 42 | +0.1649 | +0.1462 | +0.0479 | +0.1684 | +0.0723 |

| 05 / 43 | +0.1467 | +0.1370 | +0.0346 | +0.1531 | +0.0509 |

| 05 / 44 | +0.1585 | +0.1290 | +0.0606 | +0.1558 | +0.0742 |

| Среднее по гитаристам | +0.1592 | +0.1363 | +0.0474 | +0.1818 | +0.0495 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\compute_complete.json

## U-Net · фолд 01 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](01_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## Truncated U-Net · фолд 01 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](01_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## U-Net · фолд 02 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](02_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold02\final_registry.json

## Truncated U-Net · фолд 02 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](02_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold02\final_registry.json

## U-Net · фолд 03 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](03_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold03\final_registry.json

## Truncated U-Net · фолд 03 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](03_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold03\final_registry.json

## U-Net · фолд 04 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](04_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold04\final_registry.json

## Truncated U-Net · фолд 04 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](04_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold04\final_registry.json

## U-Net · фолд 05 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](05_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold05\final_registry.json

## Truncated U-Net · фолд 05 · кривые

![Train loss усреднён по батчам эпохи. Цвет обозначает вариант.](05_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold05\final_registry.json

## U-Net · активации

![Фрагмент 01_BN1-129-Eb_solo_mic. Свёрточные карты усреднены по каналам.](FullFrequencyUNet_activations.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## U-Net · полифония

![01_BN1-129-Eb_comp_mic, 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_polyphonic.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

| Вариант | Пропуски | Ложные | Лад | Высота без позиции | Переходы |

| --- | --- | --- | --- | --- | --- |

| Покадровая | 7 | 85 | 3 | 0 | 6 |

| Mamba | 4 | 69 | 0 | 0 | 5 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## U-Net · неоднозначная позиция

![01_SS1-68-E_comp_mic, 1.088 с. Красный × обозначает ошибку.](FullFrequencyUNet_ambiguous.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

| Вариант | Пропуски | Ложные | Лад | Высота без позиции | Переходы |

| --- | --- | --- | --- | --- | --- |

| Покадровая | 77 | 32 | 70 | 26 | 1 |

| Mamba | 85 | 44 | 86 | 35 | 2 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## Truncated U-Net · активации

![Фрагмент 01_BN1-129-Eb_solo_mic. Свёрточные карты усреднены по каналам.](TruncatedFrequencyUNet_activations.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## Truncated U-Net · полифония

![01_BN1-129-Eb_comp_mic, 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_polyphonic.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

| Вариант | Пропуски | Ложные | Лад | Высота без позиции | Переходы |

| --- | --- | --- | --- | --- | --- |

| Покадровая | 20 | 89 | 10 | 0 | 7 |

| Mamba | 1 | 70 | 0 | 0 | 6 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## Truncated U-Net · неоднозначная позиция

![01_SS1-68-E_comp_mic, 1.088 с. Красный × обозначает ошибку.](TruncatedFrequencyUNet_ambiguous.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

| Вариант | Пропуски | Ложные | Лад | Высота без позиции | Переходы |

| --- | --- | --- | --- | --- | --- |

| Покадровая | 75 | 53 | 197 | 194 | 3 |

| Mamba | 17 | 50 | 58 | 6 | 2 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\transfer\fold01\final_registry.json

## U-Net · controls · парные разницы

| Пара / seed | Tab F1 | Pitch F1 | TDR | Exact Match | TDR · несколько позиций |

| --- | --- | --- | --- | --- | --- |

| mlp − pointwise / 42 | -0.0041 | +0.0012 | -0.0083 | +0.0040 | -0.0056 |

| mlp − pointwise / 43 | +0.0177 | +0.0191 | -0.0004 | +0.0334 | -0.0004 |

| mlp − pointwise / 44 | +0.0132 | +0.0124 | +0.0023 | +0.0197 | +0.0023 |

| Среднее | +0.0089 | +0.0109 | -0.0021 | +0.0190 | -0.0012 |

| conv − mlp / 42 | +0.0701 | +0.0526 | +0.0299 | +0.1024 | +0.0220 |

| conv − mlp / 43 | +0.0585 | +0.0468 | +0.0199 | +0.0872 | +0.0159 |

| conv − mlp / 44 | +0.0513 | +0.0415 | +0.0166 | +0.0814 | +0.0137 |

| Среднее | +0.0600 | +0.0470 | +0.0221 | +0.0904 | +0.0172 |

| mamba − conv / 42 | +0.0086 | +0.0128 | -0.0055 | +0.0228 | -0.0039 |

| mamba − conv / 43 | -0.0005 | +0.0026 | -0.0044 | +0.0051 | -0.0034 |

| mamba − conv / 44 | -0.0031 | -0.0025 | -0.0009 | -0.0008 | -0.0008 |

| Среднее | +0.0017 | +0.0043 | -0.0036 | +0.0090 | -0.0027 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\controls\fold01\final_registry.json

## U-Net · controls · кривые

![Во всех вариантах эпоху выбирали по Validation Tab F1.](controls_FullFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\controls\fold01\final_registry.json

## Truncated U-Net · controls · парные разницы

| Пара / seed | Tab F1 | Pitch F1 | TDR | Exact Match | TDR · несколько позиций |

| --- | --- | --- | --- | --- | --- |

| mlp − pointwise / 42 | +0.0756 | +0.0753 | +0.0086 | +0.1037 | +0.0071 |

| mlp − pointwise / 43 | +0.0909 | +0.0819 | +0.0233 | +0.1292 | +0.0185 |

| mlp − pointwise / 44 | +0.0793 | +0.0677 | +0.0271 | +0.1073 | +0.0220 |

| Среднее | +0.0819 | +0.0750 | +0.0197 | +0.1134 | +0.0159 |

| conv − mlp / 42 | +0.0576 | +0.0388 | +0.0320 | +0.0549 | +0.0251 |

| conv − mlp / 43 | +0.0482 | +0.0361 | +0.0199 | +0.0455 | +0.0170 |

| conv − mlp / 44 | +0.0293 | +0.0169 | +0.0197 | -0.0008 | +0.0172 |

| Среднее | +0.0451 | +0.0306 | +0.0239 | +0.0332 | +0.0198 |

| mamba − conv / 42 | +0.0357 | +0.0394 | -0.0041 | +0.0626 | -0.0023 |

| mamba − conv / 43 | +0.0237 | +0.0197 | +0.0078 | +0.0301 | +0.0054 |

| mamba − conv / 44 | +0.0290 | +0.0280 | +0.0031 | +0.0525 | +0.0020 |

| Среднее | +0.0294 | +0.0290 | +0.0023 | +0.0484 | +0.0017 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\controls\fold01\final_registry.json

## Truncated U-Net · controls · кривые

![Во всех вариантах эпоху выбирали по Validation Tab F1.](controls_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\controls\fold01\final_registry.json

## Truncated U-Net · position · парные разницы

| Пара / seed | Tab F1 | Pitch F1 | TDR | Exact Match | TDR · несколько позиций |

| --- | --- | --- | --- | --- | --- |

| position − mamba / 42 | +0.0041 | +0.0019 | +0.0030 | +0.0151 | +0.0017 |

| position − mamba / 43 | -0.0163 | -0.0109 | -0.0082 | -0.0230 | -0.0072 |

| position − mamba / 44 | +0.0129 | +0.0131 | +0.0005 | +0.0231 | -0.0004 |

| Среднее | +0.0002 | +0.0014 | -0.0016 | +0.0051 | -0.0019 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\position\fold01\final_registry.json

## Truncated U-Net · position · кривые

![Во всех вариантах эпоху выбирали по Validation Tab F1.](position_TruncatedFrequencyUNet_curves.png)

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\position\fold01\final_registry.json

## GuitarSet · val · неоднозначные высоты

| Split / seed | Вариант | Цели | Пропуски высоты | Неверная позиция | TDR |

| --- | --- | --- | --- | --- | --- |

| val / 42 | Mamba | 173418 | 15226 | 4349 | 0.9725 |

| val / 42 | Mamba + loss | 173418 | 16670 | 4294 | 0.9726 |

| val / 43 | Mamba | 173418 | 14370 | 5116 | 0.9678 |

| val / 43 | Mamba + loss | 173418 | 14396 | 4951 | 0.9689 |

| val / 44 | Mamba | 173418 | 13693 | 5380 | 0.9663 |

| val / 44 | Mamba + loss | 173418 | 13570 | 4699 | 0.9706 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\position\fold01\compute_complete.json

В знаменатель TDR входят цели, для которых предсказана верная высота. Унисонные цели учитываются отдельно.

## GuitarSet · test · неоднозначные высоты

| Split / seed | Вариант | Цели | Пропуски высоты | Неверная позиция | TDR |

| --- | --- | --- | --- | --- | --- |

| test / 42 | Mamba | 171369 | 13014 | 3970 | 0.9749 |

| test / 42 | Mamba + loss | 171369 | 13577 | 3680 | 0.9767 |

| test / 43 | Mamba | 171369 | 12291 | 3084 | 0.9806 |

| test / 43 | Mamba + loss | 171369 | 12091 | 4233 | 0.9734 |

| test / 44 | Mamba | 171369 | 12293 | 3626 | 0.9772 |

| test / 44 | Mamba + loss | 171369 | 12060 | 3688 | 0.9769 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\position\fold01\compute_complete.json

В знаменатель TDR входят цели, для которых предсказана верная высота. Унисонные цели учитываются отдельно.

## GOAT Validation · ошибки позиции

| GOAT Validation | Тип позиции | Цели | Пропуск высоты | Верная высота, другая позиция | TDR |

| --- | --- | --- | --- | --- | --- |

| pointwise_42 | Одна | 75372 | 59354 | 0 | 1.0000 |

| pointwise_42 | Несколько | 70272 | 46434 | 8030 | 0.6631 |

| pointwise_42 | Унисон | 0 | 0 | 0 | н/д |

| pointwise_43 | Одна | 75372 | 58559 | 0 | 1.0000 |

| pointwise_43 | Несколько | 70272 | 47612 | 7822 | 0.6548 |

| pointwise_43 | Унисон | 0 | 0 | 0 | н/д |

| pointwise_44 | Одна | 75372 | 59017 | 0 | 1.0000 |

| pointwise_44 | Несколько | 70272 | 45060 | 8446 | 0.6650 |

| pointwise_44 | Унисон | 0 | 0 | 0 | н/д |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\goat_validation\compute_complete.json

## GOAT Validation · ошибки позиции

| GOAT Validation | Тип позиции | Цели | Пропуск высоты | Верная высота, другая позиция | TDR |

| --- | --- | --- | --- | --- | --- |

| mamba_42 | Одна | 75372 | 59443 | 0 | 1.0000 |

| mamba_42 | Несколько | 70272 | 42439 | 12589 | 0.5477 |

| mamba_42 | Унисон | 0 | 0 | 0 | н/д |

| mamba_43 | Одна | 75372 | 59076 | 0 | 1.0000 |

| mamba_43 | Несколько | 70272 | 43217 | 11611 | 0.5708 |

| mamba_43 | Унисон | 0 | 0 | 0 | н/д |

| mamba_44 | Одна | 75372 | 57772 | 0 | 1.0000 |

| mamba_44 | Несколько | 70272 | 39221 | 13822 | 0.5549 |

| mamba_44 | Унисон | 0 | 0 | 0 | н/д |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\goat_validation\compute_complete.json

## Ресурсы и допуск

| Модель | Вариант | Запусков | Параметры | Среднее, мин | Пик VRAM, ГиБ |

| --- | --- | --- | --- | --- | --- |

| U-Net | pointwise | 15 | 1492764 | 13.29 | 0.57 |

| U-Net | mamba | 15 | 3537052 | 17.12 | 1.97 |

| Truncated U-Net | pointwise | 15 | 311196 | 7.17 | 0.35 |

| Truncated U-Net | mamba | 15 | 3932444 | 12.09 | 1.65 |

| U-Net | mlp | 3 | 3537328 | 14.27 | 0.64 |

| U-Net | conv | 3 | 3537306 | 22.65 | 0.64 |

| Truncated U-Net | mlp | 3 | 3932720 | 8.59 | 0.38 |

| Truncated U-Net | conv | 3 | 3932698 | 8.67 | 0.38 |

| Truncated U-Net | position | 3 | 3932444 | 12.25 | 1.65 |

Источник: D:\DATA\GuitarTabsTranscription\guitarset\guitarset_followup_20261110\gpu_budget_24h.json

Всего 19.06 GPU-ч. Лимит 24, допуск целого блока по прогнозу до 22.

## Интерпретация и ограничения

U-Net. Mamba минус свёртка на Test +0.0017 Tab F1. Это сравнение относится к одному отложенному гитаристу.

Truncated U-Net. Mamba минус свёртка на Test +0.0294 Tab F1. Это сравнение относится к одному отложенному гитаристу.

Добавка к loss изменила TDR неоднозначных высот на -0.0019 и общий Tab F1 на +0.0002 на Test.

Единица оценки переноса — исполнитель. Seed измеряют вариативность оптимизации, а разные фолды используют пересекающиеся обучающие наборы. Общие композиции ограничивают вывод о новых произведениях.

Контроли и loss проверяются на одном фолде. Позиционная диагностика использует только известные струны. При нулевом числе совпавших высот TDR не определён. Гипотеза о вкладе порядка кадров требует сравнения на новых исполнителях.

В прежнем GOAT Test прирост Tab F1 у U-Net составил +0,0188, у Truncated U-Net −0,0033. Там всего три исполнения и маскированная разметка.

## Источники и воспроизводимость

Индекс SHA-256, история всех обучений и парные результаты сохранены в results.json. Визуализации основаны на зарегистрированных оценках.
