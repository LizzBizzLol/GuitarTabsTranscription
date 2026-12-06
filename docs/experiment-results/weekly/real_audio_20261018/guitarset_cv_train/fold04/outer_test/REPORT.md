Этап outer_test; complete=True. Использовано 24.63/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

TabCNNBaseline: active F1=0.7256; loss=1.3926; кадров=111830.

FullFrequencyUNet: active F1=0.7366; loss=1.2550; кадров=111830.

TruncatedFrequencyUNet: active F1=0.6710; loss=1.4343; кадров=111830.

AdditiveFrequencyEncoder: active F1=0.7384; loss=1.6437; кадров=111830.

FrequencyUNetPlusPlus: active F1=0.7436; loss=1.4348; кадров=111830.

FrequencyLinkNet: active F1=0.7314; loss=1.6997; кадров=111830.

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.