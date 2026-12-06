# Материалы лабораторной

Подборка содержит только существующие файлы. Исходники и checkpoint не скопированы и не изменены. index.html открывает документы и 15 аудиофрагментов, result.json содержит SHA-256 и источники для проверки.

Завершенный исходный Dev-эксперимент: четыре модели, пять эпох, lr=0.001. Текущий опыт lr=0.0003 не включен как завершенный результат. Результаты прежних пилотов и benchmark остаются в своих каталогах; ссылки на их сводный отчет доступны в отдельном индексе ниже.

Кривые диагностики и feature maps не доказывают детектирование тоник/обертонов. Аудиопримеры содержат промахи, ложные ноты и неверный лад, а не только удачные прогнозы. Слышимость отдельных нот требует прослушивания.

TabCNNBaseline: Val active F1 по пяти эпохам: 0.4007, 0.3867, 0.3864, 0.3945, 0.3960. Источник: оригинальный report.json.

FullFrequencyUNet: Val active F1 по пяти эпохам: 0.3904, 0.3778, 0.3679, 0.3781, 0.3698. Источник: оригинальный report.json.

TruncatedFrequencyUNet: Val active F1 по пяти эпохам: 0.4037, 0.3795, 0.3721, 0.3697, 0.3769. Источник: оригинальный report.json.

AdditiveFrequencyEncoder: Val active F1 по пяти эпохам: 0.3855, 0.3736, 0.3698, 0.3790, 0.3744. Источник: оригинальный report.json.

## Источники

- D:\DATA\GuitarTabsTranscription\dev\diagnostics\valya_20261014
- D:\DATA\GuitarTabsTranscription\dev\error_examples\audio_valya_20261014
- D:\DATA\GuitarTabsTranscription\guitarset\prepared_precision_v2
- D:\DATA\GuitarTabsTranscription\dev\experiments\dev_fp32_seed42_20261012
- D:\DATA\GuitarTabsTranscription\reports\diagnostics_17f2895a45c4
