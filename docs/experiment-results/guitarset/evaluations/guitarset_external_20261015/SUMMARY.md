Восемь best-checkpoint заранее выбраны по SynthTab Dev Val. Четыре архитектуры, LR=0.0003 без WD и с Adam WD=0.0001. Ни обучения, ни подбора параметров на GuitarSet, ни SynthTab Test.

GuitarSet mono-mic: 357 записей, 680553 кадров; три записи в карантине. CUDA FP32, batch256, context1, num_workers0, строгая детерминированность. Струны 6→1; лады0–24, тишина25.

Далее: Dev Val F1 → GuitarSet pooled active F1 [95% CI]; loss, macro F1 по трекам. CI: 1000 bootstrap-повторов по 30 композиционным группам, seed42; одинаковые выборки для всех вариантов. Это неопределенность внешнего набора, не повторных обучений.

TabCNNBaseline | без WD: 0.3911 → 0.3163 [0.2742; 0.3624]; loss=4.666, macro=0.2786.

TabCNNBaseline | WD: 0.3990 → 0.3300 [0.2867; 0.3789]; loss=4.674, macro=0.2917.

FullFrequencyUNet | без WD: 0.3952 → 0.3053 [0.2630; 0.3523]; loss=5.502, macro=0.2704.

FullFrequencyUNet | WD: 0.3981 → 0.3109 [0.2677; 0.3572]; loss=5.289, macro=0.2758.

TruncatedFrequencyUNet | без WD: 0.4171 → 0.2637 [0.2168; 0.3157]; loss=4.487, macro=0.2347.

TruncatedFrequencyUNet | WD: 0.4147 → 0.2627 [0.2152; 0.3149]; loss=4.464, macro=0.2336.

AdditiveFrequencyEncoder | без WD: 0.3945 → 0.3072 [0.2655; 0.3536]; loss=6.402, macro=0.2714.

AdditiveFrequencyEncoder | WD: 0.4010 → 0.3161 [0.2733; 0.3637]; loss=5.369, macro=0.2802.

Метрики разных корпусов нельзя напрямую трактовать как ухудшение на одном и том же Test. Pooled F1 считается по суммарным TP/FP/FN, macro — среднее F1 записей. Неверный звучащий лад дает FP и FN.

Оценка исследовательская: после просмотра GuitarSet уже не является нетронутой проверкой для дальнейшего подбора. Один train seed не доказывает превосходство архитектуры.