# dev_final_evaluate | варианты 1–6

Этап: dev_final_evaluate. Завершён: True. Накопленный бюджет GPU-этапов: 0.19/30ч.

Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.

SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.

TabCNNBaseline_seed42: F1=0.5138, loss=2.9593, кадров=203763.

TabCNNBaseline_seed43: F1=0.5315, loss=3.3421, кадров=203763.

TabCNNBaseline_seed44: F1=0.5345, loss=3.2852, кадров=203763.

FullFrequencyUNet_seed42: F1=0.5205, loss=3.2534, кадров=203763.

FullFrequencyUNet_seed43: F1=0.5516, loss=3.2239, кадров=203763.

FullFrequencyUNet_seed44: F1=0.5341, loss=3.5653, кадров=203763.

# dev_final_evaluate | варианты 7–12

Этап: dev_final_evaluate. Завершён: True. Накопленный бюджет GPU-этапов: 0.19/30ч.

Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.

SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.

TruncatedFrequencyUNet_seed42: F1=0.5045, loss=2.3795, кадров=203763.

TruncatedFrequencyUNet_seed43: F1=0.4898, loss=2.3521, кадров=203763.

TruncatedFrequencyUNet_seed44: F1=0.5078, loss=2.3361, кадров=203763.

AdditiveFrequencyEncoder_seed42: F1=0.5261, loss=4.1202, кадров=203763.

AdditiveFrequencyEncoder_seed43: F1=0.5515, loss=3.7492, кадров=203763.

AdditiveFrequencyEncoder_seed44: F1=0.5257, loss=3.6577, кадров=203763.

# dev_final_evaluate | варианты 13–18

Этап: dev_final_evaluate. Завершён: True. Накопленный бюджет GPU-этапов: 0.19/30ч.

Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.

SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.

FrequencyUNetPlusPlus_seed42: F1=0.5395, loss=3.2074, кадров=203763.

FrequencyUNetPlusPlus_seed43: F1=0.5550, loss=3.2434, кадров=203763.

FrequencyUNetPlusPlus_seed44: F1=0.5332, loss=3.5855, кадров=203763.

FrequencyLinkNet_seed42: F1=0.5146, loss=3.4412, кадров=203763.

FrequencyLinkNet_seed43: F1=0.5288, loss=4.1350, кадров=203763.

FrequencyLinkNet_seed44: F1=0.5497, loss=3.4924, кадров=203763.

# Оговорки, примеры и источники

Карантинные записи не исправлялись и не включались. Точные дубликаты, пересекающие части CV, исключаются целыми компонентами только из данного fold. Composition IDs сохраняются.

Best выбран только по Val. Наружные GuitarSet folds оцениваются после закрепления всех36 best-checkpoint; по их результатам последующие модели не перенастраиваются.

Ошибки по струнам, precision/recall, confusion matrices, пропуски, ложные ноты и неверные лады сохраняются в report.json и per-track receipts. Примеры PNG/WAV и listen.html лежат в examples каждого оценённого варианта.

Карты слоёв - активации, не доказанные детекторы нот. Истинную слышимость аннотированной ноты нельзя автоматически вывести из картинки.

Графики строятся только из сохранённых чисел. Недостающие задания/эпохи не достраиваются. Пауза/выключение не входят в бюджет активных GPU-этапов.

Индекс: sources.json, report.json, PNG и pdf_preview. Все страницы PDF требуют визуальной проверки агентом после экспорта; флаг проверки не выставляется автоматически.