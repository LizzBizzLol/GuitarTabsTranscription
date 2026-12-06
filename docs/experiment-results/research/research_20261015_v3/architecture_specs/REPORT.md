# Спецификации 1D U-Net++ и LinkNet

Предложения, не реализованные модели и не точное воспроизведение 2D-статей. Вход [B,1,256], выход сырых logits [B,6,26], струны 6→1. Общий контекст 1; частотные операции не смешивают время с каналами. Без softmax, дополнительных скрытых heads и предварительно обученных весов.

U-Net++: уровни i=0..3 с каналами 32/64/128/256 и частотой 256/128/64/32. Каждый X(i,0): два Conv1d(k=3,p=1,bias=True)→BatchNorm1d→ReLU; перед уровнями i>0 MaxPool1d(2). Для j=1..3 и i<4-j: X(i,j)=double_block(cat[X(i,0),...,X(i,j-1),up(X(i+1,j-1))]). Каждый up отдельный ConvTranspose1d(C[i+1],C[i],k=2,stride=2,bias=True); concat только по каналам. У всех блоков BN eps=1e-5, momentum=0.1; inplace=False.

Выход U-Net++ только X(0,3), Flatten 8192; шесть независимых Linear(8192,26) с bias=True. Deep supervision, dropout, pruning и промежуточные heads отсутствуют. Имена будущих hooks encoder.0..2: выходы X(0,0), X(1,0), X(2,0) до pooling; четвертый encoder.3=X(3,0). Dense-блоки отдельно nested.<i>_<j>, upsampling отдельно ups.<i>_<j>.

LinkNet: stem Conv1d(1,32,k=3,p=1,bias=False)→BN→ReLU сохраняет 256. Три encoder-блока по два residual units: E1=64x128, E2=128x64, E3=256x32. Первый unit каждого уровня: Conv3 stride2→BN→ReLU→Conv3 stride1→BN; shortcut Conv1 stride2→BN; сумма→ReLU. Второй unit: две Conv3 stride1 с BN, ReLU между ними, identity shortcut, сумма→ReLU. Все Conv bias=False, BN eps=1e-5/momentum=0.1.

LinkNet decoder: D(a→b)=Conv1(a,a/4)→BN→ReLU→ConvTranspose1d(a/4,a/4,k=3,stride=2,p=1,output_padding=1)→BN→ReLU→Conv1(a/4,b)→BN→ReLU; bias=False. Последовательно ReLU(D(256→128)(E3)+E2), ReLU(D(128→64)(...)+E1), ReLU(D(64→32)(...)+stem). Финал 32x256, Flatten8192, шесть Linear(8192,26,bias=True). Нет concat, pooling после decoder, pretrained ResNet или segmenting pixel-head.

LinkNet hooks encoder.0 и encoder.2 снимают E1 и E3 после residual ReLU. Полноценный decoder отличает его от нашего AdditiveFrequencyEncoder. Проверять n_mels положительное кратное 8, непустой floating вход [B,1,n_mels], конечность; размер Linear=32*n_mels. Такие же проверки для U-Net++.

Аналитический расчет trainable parameters (включая bias и BN gamma/beta, без BN running buffers): U-Net++ 2,054,620; LinkNet 2,278,204. Каждая голова имеет 8192*26+26 параметров; вместе 1,278,108. Полная разбивка узлов находится в result.json.

Будущее честное сравнение: одни Dev Train/Val, seed42, новые веса, единый выбранный LR и бюджет, batch256 FP32, context1, тот же GuitarTabLoss и sampler. Сопоставимость данных не означает равенство емкости; число параметров показывать явно. Сейчас никакие веса не создаются и forward/backward моделей не запускается.

До реализации нужны CPU shape/backward/state_dict/hook tests, проверка строгой CUDA-детерминированности и resume; интеграция с loss/runner без изменения старых архитектур. Источники сохранены с SHA-256 и commit официального кода; скачанные файлы не исполняются.

## Источники

- https://arxiv.org/abs/1807.10165
- https://raw.githubusercontent.com/MrGiovanni/UNetPlusPlus/e9153d4243e7bb67880c380ce803b176c81476f1/keras/helper_functions.py
- https://arxiv.org/abs/1707.03718
- https://raw.githubusercontent.com/e-lab/LinkNet/8805ef7ea91f8cd77edf2897514fa85f21aa3c51/models/model.lua
