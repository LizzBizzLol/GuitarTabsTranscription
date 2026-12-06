# Артефакты короткого Dev-пилота

Источник чисел: report.json и batch_256/<model>/result.json.
Состав выборки: selection.json; конфигурация: config.json.
Все изображения относятся к одному короткому проходу, не к полному обучению.

- batch_256/model_comparison.png: реальные Train/Val loss и Val active F1 всех четырех моделей. Одна эпоха означает одну точку, а не восстановленную кривую.
- batch_256/<model>/artifacts/step_loss.png: loss каждого из 128 завершенных шагов; исходные точки в ../step_loss.json.
- batch_256/<model>/artifacts/learning_curves.png: реальные эпохальные метрики; источник curves.json рядом.
- batch_256/<model>/artifacts/features_epoch_000_sample_*.png: карты первого и глубокого слоя до обучения.
- batch_256/<model>/artifacts/features_epoch_001_sample_*.png: те же звучащие Val-примеры после прохода. Метаданные в example_*.json.

Имена моделей: TabCNNBaseline, FullFrequencyUNet, TruncatedFrequencyUNet,
AdditiveFrequencyEncoder. Активации не являются доказанными детекторами
тоник и обертонов. Пилотный F1 не дает окончательного рейтинга качества.
Test не использовался, пилотные веса не переносятся в основной эксперимент.
