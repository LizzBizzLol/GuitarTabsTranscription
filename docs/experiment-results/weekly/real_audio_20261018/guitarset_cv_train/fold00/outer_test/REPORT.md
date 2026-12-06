Этап outer_test; complete=True. Использовано 24.56/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

TabCNNBaseline: active F1=0.6847; loss=4.5815; кадров=111563.

FullFrequencyUNet: active F1=0.6858; loss=3.9195; кадров=111563.

TruncatedFrequencyUNet: active F1=0.6303; loss=3.6542; кадров=111563.

AdditiveFrequencyEncoder: active F1=0.6532; loss=5.3062; кадров=111563.

FrequencyUNetPlusPlus: active F1=0.6537; loss=6.6177; кадров=111563.

FrequencyLinkNet: active F1=0.6596; loss=5.9478; кадров=111563.

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.