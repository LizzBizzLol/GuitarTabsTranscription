Этап outer_test; complete=True. Использовано 24.65/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

TabCNNBaseline: active F1=0.6673; loss=1.3359; кадров=114290.

FullFrequencyUNet: active F1=0.6856; loss=1.4518; кадров=114290.

TruncatedFrequencyUNet: active F1=0.6148; loss=1.6346; кадров=114290.

AdditiveFrequencyEncoder: active F1=0.6702; loss=1.6500; кадров=114290.

FrequencyUNetPlusPlus: active F1=0.6948; loss=1.4587; кадров=114290.

FrequencyLinkNet: active F1=0.6790; loss=1.4243; кадров=114290.

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.