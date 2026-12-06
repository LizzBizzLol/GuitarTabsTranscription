Этап outer_test; complete=True. Использовано 24.62/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

TabCNNBaseline: active F1=0.6916; loss=1.4018; кадров=114290.

FullFrequencyUNet: active F1=0.7179; loss=1.9185; кадров=114290.

TruncatedFrequencyUNet: active F1=0.6135; loss=1.5638; кадров=114290.

AdditiveFrequencyEncoder: active F1=0.7040; loss=1.5859; кадров=114290.

FrequencyUNetPlusPlus: active F1=0.7168; loss=1.9026; кадров=114290.

FrequencyLinkNet: active F1=0.7070; loss=1.4422; кадров=114290.

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.