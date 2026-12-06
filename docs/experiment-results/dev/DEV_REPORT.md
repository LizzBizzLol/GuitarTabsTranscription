# SynthTab Dev: подготовка

Допущено 168 записей, отказов 3.
Длительность допустимого аудио: 8.78 ч.
Кадры по split: {'test': 203763, 'train': 1572472, 'val': 200261}. Группы: {'test': 17, 'train': 132, 'val': 17}.
Тишина среди позиций струна/кадр: 76.9%.
Спектрограммы и labels: около 1.97 ГиБ.
Тембры (число аудиофайлов): {'gibson_thumb_nonoise_mono_body': 2, 'luthier_finger_nonoise_mono_body': 3, 'luthier_pick_nonoise_mono_body': 3, 'martin_finger_nonoise_mono_body': 3, 'martin_pick_nonoise_mono_body': 3, 'taylor_finger_nonoise_mono_body': 3, 'taylor_pick_nonoise_mono_body': 3, 'eclipse_clean_neck_nonoise_stereo': 9, 'lespaul_clean_both_nonoise_stereo': 9, 'lespaul_clean_bridge_nonoise_stereo': 9, 'peregrine_clean_both_nonoise_stereo': 9, 'peregrine_clean_bridge_nonoise_stereo': 9, 'peregrine_clean_neck_nonoise_stereo': 9, 'semihollow_clean_finger_nonoise_stere': 9, 'semihollow_clean_pick_nonoise_stere': 9, 'stratocaster_clean_bridge_nonoise_stere': 9, 'stratocaster_clean_bridgemid_nonoise_stere': 8, 'stratocaster_clean_neck_nonoise_stere': 9, 'stratocaster_clean_neckmid_nonoise_stere': 9, 'telecaster_clean_bridge_nonoise_stere': 9, 'telecaster_clean_neck_nonoise_stere': 9, 'vintage_clean_bridge_nonoise_stereo': 9, 'vintage_clean_neck_nonoise_stereo': 9, 'lespaul_clean_neck_nonoise_stereo': 5}.

Сбалансированность не предполагается: ниже реальное распределение классов,
в statistics.json — абсолютные числа. Баланс по ладам, струнам и тембрам
не означает одинаковое число каждого класса, особенно тишины.

![Распределение разметки](class_distribution.png)

Отказы исключаются целыми треками; ноты не исправлены. Пересечения с Full
записаны в monitors/dev_audit/synthtab_dev/overlap.json. Test не оценивался:
его labels использованы только для описания состава, не для подбора модели.
Фиксированные звучащие Val-примеры: validation_examples.json.
Основное обучение ещё не запускалось.

## Предварительный бюджет
Это экстраполяция скорости Les Paul, не замер Dev: только Train,
без Val, checkpoint и инициализации. Не гарантированный срок.

- TabCNNBaseline: 5 эпох, ориентир 6.58 ч только Train.
- FullFrequencyUNet: 5 эпох, ориентир 6.18 ч только Train.
- TruncatedFrequencyUNet: 5 эпох, ориентир 5.40 ч только Train.
- AdditiveFrequencyEncoder: 5 эпох, ориентир 4.74 ч только Train.

Неактивный проект конфигурации: training_config.proposed.json.
Основные настройки не изменены, обучение не запускалось.
