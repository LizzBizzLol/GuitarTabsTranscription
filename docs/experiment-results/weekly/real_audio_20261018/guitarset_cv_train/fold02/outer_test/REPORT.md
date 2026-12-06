Этап outer_test; complete=True. Использовано 24.60/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

TabCNNBaseline: active F1=0.7187; loss=1.3080; кадров=114290.

FullFrequencyUNet: active F1=0.7425; loss=1.9493; кадров=114290.

TruncatedFrequencyUNet: active F1=0.6640; loss=1.4914; кадров=114290.

AdditiveFrequencyEncoder: active F1=0.7248; loss=2.0490; кадров=114290.

FrequencyUNetPlusPlus: active F1=0.7444; loss=2.0975; кадров=114290.

FrequencyLinkNet: active F1=0.7367; loss=1.8581; кадров=114290.

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.