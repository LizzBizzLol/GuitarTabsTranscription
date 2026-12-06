# guitarset_transfer_complete | варианты 1–6

Этап: guitarset_transfer_complete. Завершён: True. Накопленный бюджет GPU-этапов: 0.39/30ч.

Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.

SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.

TabCNNBaseline_seed43: F1=0.3345, loss=5.4928, кадров=680553.

TabCNNBaseline_seed44: F1=0.3262, loss=5.2300, кадров=680553.

FullFrequencyUNet_seed43: F1=0.3021, loss=5.7334, кадров=680553.

FullFrequencyUNet_seed44: F1=0.3141, loss=5.9557, кадров=680553.

TruncatedFrequencyUNet_seed43: F1=0.2610, loss=4.4413, кадров=680553.

TruncatedFrequencyUNet_seed44: F1=0.2617, loss=4.5056, кадров=680553.

# guitarset_transfer_complete | варианты 7–12

Этап: guitarset_transfer_complete. Завершён: True. Накопленный бюджет GPU-этапов: 0.39/30ч.

Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.

SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.

AdditiveFrequencyEncoder_seed43: F1=0.3039, loss=6.1749, кадров=680553.

AdditiveFrequencyEncoder_seed44: F1=0.3117, loss=5.7606, кадров=680553.

FrequencyUNetPlusPlus_seed43: F1=0.3012, loss=5.6724, кадров=680553.

FrequencyUNetPlusPlus_seed44: F1=0.3109, loss=6.2164, кадров=680553.

FrequencyLinkNet_seed43: F1=0.3270, loss=6.3792, кадров=680553.

FrequencyLinkNet_seed44: F1=0.3308, loss=5.7780, кадров=680553.

# Оговорки, примеры и источники

Карантинные записи не исправлялись и не включались. Точные дубликаты, пересекающие части CV, исключаются целыми компонентами только из данного fold. Composition IDs сохраняются.

Best выбран только по Val. Наружные GuitarSet folds оцениваются после закрепления всех36 best-checkpoint; по их результатам последующие модели не перенастраиваются.

Ошибки по струнам, precision/recall, confusion matrices, пропуски, ложные ноты и неверные лады сохраняются в report.json и per-track receipts. Примеры PNG/WAV и listen.html лежат в examples каждого оценённого варианта.

Карты слоёв - активации, не доказанные детекторы нот. Истинную слышимость аннотированной ноты нельзя автоматически вывести из картинки.

Графики строятся только из сохранённых чисел. Недостающие задания/эпохи не достраиваются. Пауза/выключение не входят в бюджет активных GPU-этапов.

Индекс: sources.json, report.json, PNG и pdf_preview. Все страницы PDF требуют визуальной проверки агентом после экспорта; флаг проверки не выставляется автоматически.