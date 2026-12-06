# Артефакты лабораторной

- [loaders.png](loaders.png): Пять загрузчиков: одинаковые примеры, batch 256, FP32; без времени подготовки и инициализации.
- [batch_amp_speed.png](batch_amp_speed.png): Скорость режимов. Размер батча и AMP меняют математический режим; это не рейтинг качества.
- [loading_compute.png](loading_compute.png): Время получения батчей и вычислений в полном измеряемом проходе.
- [diagnostic_step_loss.png](diagnostic_step_loss.png): Реальные loss каждого измеренного шага packed/FP32/batch256, после прогрева.
- [pilot_TabCNNBaseline.png](pilot_TabCNNBaseline.png): Короткий пилот; одна эпоха является одной точкой, отсутствующие точки не выдуманы.
- [pilot_features_TabCNNBaseline.png](pilot_features_TabCNNBaseline.png): Один и тот же звучащий Val-кадр; веса короткого пилота. Карты не доказывают распознавание тоник/обертонов.
- [pilot_FullFrequencyUNet.png](pilot_FullFrequencyUNet.png): Короткий пилот; одна эпоха является одной точкой, отсутствующие точки не выдуманы.
- [pilot_features_FullFrequencyUNet.png](pilot_features_FullFrequencyUNet.png): Один и тот же звучащий Val-кадр; веса короткого пилота. Карты не доказывают распознавание тоник/обертонов.
- [pilot_TruncatedFrequencyUNet.png](pilot_TruncatedFrequencyUNet.png): Короткий пилот; одна эпоха является одной точкой, отсутствующие точки не выдуманы.
- [pilot_features_TruncatedFrequencyUNet.png](pilot_features_TruncatedFrequencyUNet.png): Один и тот же звучащий Val-кадр; веса короткого пилота. Карты не доказывают распознавание тоник/обертонов.
- [pilot_AdditiveFrequencyEncoder.png](pilot_AdditiveFrequencyEncoder.png): Короткий пилот; одна эпоха является одной точкой, отсутствующие точки не выдуманы.
- [pilot_features_AdditiveFrequencyEncoder.png](pilot_features_AdditiveFrequencyEncoder.png): Один и тот же звучащий Val-кадр; веса короткого пилота. Карты не доказывают распознавание тоник/обертонов.