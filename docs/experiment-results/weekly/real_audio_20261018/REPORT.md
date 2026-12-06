Этап real_audio_20261018; complete=True. Использовано 24.65/45 GPU-часов.

Продление бюджета разрешено Лизой отдельно; исходный30ч бюджет, регистрация SynthTab Test, оценки и пилоты не изменены. Уже использованное время перенесено полностью.

GuitarSet: новый исполнитель, НЕ новые композиции. Train4 исполнителя, Val следующий, Test исключённый; исходные composition IDs сохранены. AdamLR=.0003 WD0, seed42, batch256FP32, пять эпох.

Best выбирается только по Val. Все36 best закреплены до наружной оценки. Карты активаций не являются доказанными детекторами нот.

AdditiveFrequencyEncoder: mean performer F1=0.7023,95% paired bootstrap [0.6762;0.7263].

FrequencyLinkNet: mean performer F1=0.7084,95% paired bootstrap [0.6827;0.7317].

FrequencyUNetPlusPlus: mean performer F1=0.7167,95% paired bootstrap [0.6866;0.7411].

FullFrequencyUNet: mean performer F1=0.7170,95% paired bootstrap [0.6965;0.7360].

TabCNNBaseline: mean performer F1=0.6993,95% paired bootstrap [0.6828;0.7155].

TruncatedFrequencyUNet: mean performer F1=0.6434,95% paired bootstrap [0.6247;0.6623].

Источник чисел: report.json; track receipts, WAV/PNG/listen.html - в каталогах оценок. Общие кривые и карты - в artifacts каждой модели/fold.

Шесть исполнителей и один seed ограничивают статистические выводы. Три режима: SynthTab Test, перенос без дообучения и обучениеGuitarSet - сравнивать отдельно.