# План обучения на SynthTab

## GOAT: Новый Утверждённый План, 21 Октября 2026

ЗАВЕРШЕНО25.10.2026 06:17 +05:00: все22fits=3базы+19голов,5/10полных эпох,
last/best SHA,finite weights/optimizer,history/cursor0,best=maxVal/request/cache
проверены. Последний pointwise44 Val=.1650318911. final_registry закреплён ДО
Test;15comparisons/270receipts, маски/агрегация и bootstrap1000 seed42 по3группам
повторно проверены. Ledger inactive175254.5793837с=48.6818/72ч.
Итоговый Test Mamba T33 seed42/43/44=.218035/.090052/.200758,
pointwise=.296592/.336568/.348922; средние.169615/.327361. Польза Mamba
на этом ограниченном masked Test не подтверждена. Покрытие30.1210%,3Test-группы
player1; активные доказанные цели только у струн1-2. Не полный GOAT/не новые исполнители.
Отчёт вне Git: goat/goat_mamba_20261021/final_report_v1 в D:\DATA\GuitarTabsTranscription.
JSON/Markdown/PDF, реальные кривые, cost/error examples,947sourceSHA;
все15PDF-страниц PNG просмотрены, min11pt, pdf_checks.json/report_complete.json готовы.
Compute receipt сохранён неизменным; финальное QA закреплено отдельным report_complete.
Дополнительных опытов/настройки после Test нет. Наблюдение goat-mamba завершено.

Проверено25.10.2026 04:12 +05:00: Mamba Truncated T33 LR.0001 WD.0001 seed44
завершена10эпох/32620шагов; best masked Val=.1688826066(epoch2).
Last/best SHA,history10/cursor0,60Adam state,finite weights,best=maxVal
CPU-проверены. Готовы18/19голов. Идёт последний pointwise seed44,
epoch2/step4961; затем закрепить22fits/final_registry ДО Test.
Parent23048 здоров,error=null; бюджет46.9341/72GPUч. Test пока закрыт,
настройки после выбора не менялись, дополнительных опытов нет.

Проверено25.10.2026 01:42 +05:00: pointwise Truncated seed43 завершён
10эпох/32620шагов; best masked Val=.1645845367(epoch10), Mamba43=.1555499170.
Это Val/head-seed variability на том же frozen backbone, не Test и не
независимые encoder fits. Last/best SHA,history10/cursor0,16Adam state,
finite weights,best=maxVal CPU-проверены. Готовы17/19голов.
Mamba seed44 epoch1/step3049, далее только pointwise44.
Parent23048 здоров,error=null; бюджет44.4347/72GPUч. Test закрыт,
настройки после выбора не менялись, дополнительных опытов нет.

Проверено24.10.2026 23:42 +05:00: финальная Mamba T33 LR.0001 WD.0001 seed43
завершена10эпох/32620шагов; best masked Val=.1555499170(epoch2),
seed42=.1817145716. Это head-seed variability на том же frozen backbone,
не независимый encoder repeat и не Test. Last/best SHA,history10/cursor0,
60Adam state,finite weights,best=maxVal CPU-проверены. Готовы16/19голов.
Pointwise seed43 epoch2/step4398; затем Mamba44/pointwise44.
Parent23048 здоров,error=null; бюджет42.4347/72GPUч. Test закрыт,
настройки после выбора не менялись, дополнительных опытов нет.

Проверено24.10.2026 21:12 +05:00: последняя grid LR.001 WD.0001 завершена
10эпох/32620шагов; best masked Val=.1557349790(epoch8). Last/best SHA,
history10/cursor0,60Adam state,finite weights,best=maxVal CPU-проверены.
Готовы15/19голов. Все6комбинаций(default reuse) и final_selection проверены:
Truncated T33 LR.0001 WD.0001,Val=.1817145716; равенство с WD0 разрешено
закреплённой меньшей стоимостью8589.1454с против8779.7555с.
Началась Mamba seed43 на том же frozen backbone; далее pointwise43/Mamba44/
pointwise44. Это повторы голов, не независимые encoder fits. Test закрыт.
Parent23048 здоров,error=null; бюджет39.93/72GPUч. Elapsed2894.0848с последней
grid относится только к последнему resume; полную стоимость брать из ledger/accounting.

Продолжено по явной просьбе Лизы24.10.2026 20:10 +05:00. Та же очередь
supervision_resume --resume, checkpoint21596/epoch6/next_batch2024;
61CPU-тест успешен, original registration/extension/checkpoint/cache audit пройден.
Флаг остановки текущего worker сохранён как stop.user_pause_20261024_200910.request.
Подтверждён свежий шаг21699 седьмой эпохи, parent23048,error=null,
скорость63блока/с; новый resume_20261024_200910.stderr.log пустой.
Ledger до старта inactive140031.3104574с=38.8976/72ч, без сброса/учёта паузы.
14готовых голов переиспользованы, Test закрыт; goat-mamba снова ACTIVE.
Прежняя пауза ниже историческая; pinned-код/данные/config не менялись.

Пауза по явной просьбе Лизы24.10.2026 17:54 +05:00. Отправлен штатный
supervision_resume --stop, goat-mamba PAUSED. После долгого GPU-батча Лиза
разрешила принудительное завершение, но worker успел штатно завершиться ДО
сигнала: parent stopped, процессы24272/32500 и WSLworker3176 завершены.
Сохранён текущий T33 LR.001 WD.0001 checkpoint step21596/epoch6/next_batch2024:
6полных эпох,60Adam state,finite weights,request identity CPU-проверены.
Ledger inactive140031.3104574с=38.8976/72ч, бюджет не сбрасывался.
14/19голов готовы, Test закрыт. Ничего не возобновлять до новой просьбы Лизы.

Проверено24.10.2026 16:10 +05:00: T33 LR.001 WD0 завершена10эпох/
32620шагов; best masked Val=.1716037563(epoch8). Last/best SHA,
history10/cursor0,60Adam state,finite weights,best=maxVal CPU-проверены.
Готовы14/19голов. Последняя новая grid-комбинация LR.001 WD.0001:
epoch2/step6111. Выбор по Val ещё не завершён, Test закрыт.
Parent24272 жив,heartbeat свежий,error=null; бюджет37.1673/72GPUч.
Default переиспользуется, pinned-код/данные/config не менялись.

Проверено24.10.2026 13:40 +05:00: T33 LR.0003 WD.0001 завершена10эпох/
32620шагов; best masked Val=.1809426123(epoch8). Last/best SHA,
history10/cursor0,60Adam state,finite weights,best=maxVal CPU-проверены.
Готовы13/19голов. Это промежуточный Val одного seed, не финальный выбор/Test.
Следующая зарегистрированная комбинация T33 LR.001 WD0:epoch2/step5601.
Parent24272 жив,heartbeat свежий,error=null; бюджет34.6692/72GPUч.
Test закрыт, default переиспользуется, pinned-код/данные/config не менялись.

Проверено24.10.2026 11:10 +05:00: T33 LR.0001 WD.0001 завершена10эпох/
32620шагов; best masked Val=.1817145716(epoch8), как у LR.0001 WD0.
Last/best SHA,history10/cursor0,60Adam state,finite weights,best=maxVal
CPU-проверены. Готовы12/19голов. Это Val одного seed, не финальный выбор/Test.
Следующая зарегистрированная комбинация T33 LR.0003 WD.0001:epoch2/step5062.
Parent24272 жив,heartbeat свежий,error=null; бюджет32.1680/72GPUч.
Test закрыт, default переиспользуется, pinned-код/данные/config не менялись.

Проверено24.10.2026 08:40 +05:00: первая новая grid-комбинация T33 LR.0001 WD0
завершена10эпох/32620шагов, best masked Val=.1817145716(epoch8),
default=.1781839501,delta+.0035306215. Last/best SHA,history10/cursor0,
60Adam state,finite weights,best=maxVal CPU-проверены. Готовы11/19голов.
Это промежуточный Val одного seed, не финальный выбор и не Test.
Следующая зарегистрированная комбинация T33 LR.0001 WD.0001:epoch2/step4266.
Parent24272 жив,heartbeat свежий,error=null; бюджет29.6663/72GPUч.
Test закрыт, default переиспользуется, pinned-код/данные/config не менялись.

Проверено24.10.2026 06:11 +05:00: T1-контроль завершён10эпох/32620шагов,
best masked Val=.1650030235(epoch4), окно33=.1781839501,delta+.0131809266.
Это предварительное Val-сравнение одного head seed, не доказательство по Test.
Last/best SHA,history10/cursor0,finite weights,best=maxVal CPU-проверены.
Готовы10/19голов; началась зарегистрированная сетка: T33 LR.0001 WD0,
epoch2/step3517. Parent24272 здоров,error=null; ledger97783.3271с=27.1620/72ч.
Default T33 LR.0003 WD0 переиспользовать, Test закрыт, новые настройки не добавлять.

Проверено24.10.2026 04:11 +05:00: T257 завершено10эпох/32620шагов,
best masked Val=.1512201176(epoch1), elapsed23171.1562с; last/best SHA,
history10/cursor0,finite weights,best=maxVal CPU-проверены. Все4окна готовы:
T33=.1781839501,T65=.1691851219,T129=.1647618407,T257=.1512201176.
window_selection.json закрепилT33 только по Val. Готовы9/19голов.
Идёт T1-контроль без переноса состояния между целевыми кадрами,epoch3/step6907.
Parent24272 здоров,error=null; ledger90584.0098с=25.1622/72ч. Test закрыт,
послеT1 зарегистрированная сеткаLR/WD,совпавшийdefault не повторять.

Проверено23.10.2026 21:40 +05:00: T129 завершено10эпох/32620шагов;
best masked Val=.1647618407(epoch4), нижеT33=.1781839501 иT65=.1691851219.
Last/best SHA,history10/cursor0,finite weights,best=maxVal CPU-проверены.
Elapsed2265.7581с в этом report относится ТОЛЬКО к последнему resume; полную
стоимость брать из gpu_task_accounting/ledger, не выдавать её за2265с.
НачатоT257,epoch1/step2798,parent24272 здоров,error=null. Готовы8/19голов,
окно ещё не выбрано окончательно; Test закрыт. Ledger67149.4685с=18.6526/72ч.

Актуально23.10.2026 20:43 +05:00: после сообщения Лизы о выключении ПК
панель8765 снова запущена (HTTP200), та же очередь продолжена через
supervision_resume --resume. Предыдущий worker завершился без Python traceback;
ledger уже inactive,63667.8637с=17.6855/72ч, сброс/добавление времени выключения
не требовались. Checkpoint T129 step28000/epoch8/next_batch1904 CPU-проверен:
8полных эпох,60Adam state, конечные веса. 61тест повторно успешен.
Новый parent24272, WSLworker359: свежий прогресс step28014 девятой эпохи,
error=null. Семь готовых голов переиспользованы, исходный code identity не менялся.
Наблюдение goat-mamba ACTIVE, прежний u-net-linknet не возобновлять.

Проверено22.10.2026 21:53 +05:00: Truncated Mamba T33 завершена,
10эпох/32620шагов; best masked Val=.1781839501(epoch8), выше T65=.1691851219.
Last/best SHA,history10,cursor0,finite weights,best=maxVal CPU-проверены.
Окно ещё не выбрано окончательно: T129 обучается epoch2/step3915, далееT257.
Готовы7/19голов, parent24492 здоров,error=null. Ledger53774.8952с=14.9375/72ч.
Только Val одного seed; Test закрыт, T65 не повторять, pinned-код не менять.

Проверено22.10.2026 19:23 +05:00: завершены все6исходных голов/3пары T65,
Truncated Mamba10эпох/32620шагов, best masked Val=.1691851219(epoch8)
против его pointwise=.1596122918,delta+.0095728301. Last/best SHA,history10,
finite weights,best=maxVal CPU-проверены. hybrid_selection.json закрепил
Truncated как лучший из3гибридов только по Val. Это один head seed, не Test.
Начато утверждённое окно33:Truncated Mamba epoch2/step5473. Parent24492 здоров,
ошибка null, без новых ошибок stderr. Ledger44776.2424с=12.4378/72GPUч.
Далее129/257, T65 переиспользовать; никаких настроек вне зарегистрированной сетки.

Проверено22.10.2026 16:23 +05:00: Truncated pointwise T65 завершён,
10эпох/32620шагов, best masked Val=.1596122918(epoch4), elapsed7579.5662с.
CPU-аудит last/best SHA,history10,cursor0,finite weights,best=maxVal успешен.
Завершены5/19голов. Последняя из3первичных Mamba T65 (Truncated) обучается
epoch2/step3673, parent24492 здоров,error=null. Test закрыт, ledger33972.6378с
=9.4368/72GPUч. Выбор лучшего гибрида ещё не выполнен, настройки не менять.

Проверено22.10.2026 14:23 +05:00: Full Mamba T65 завершена10эпох/32620шагов.
Best masked Val=.1128973072(epoch10), control=.1096410754,delta+.0032562319.
Небольшой Val-прирост на одном seed, не Test/не доказанная обобщаемая польза.
CPU-проверены last/best SHA, history10/cursor0, finite weights и best=maxVal.
Завершены4/19голов. Truncated pointwise epoch2/step5446, parent24492 здоров,
новые stderr пустые; ledger26780.7808с=7.4391/72GPUч. Test закрыт.

Проверено22.10.2026 13:23 +05:00: Full pointwise T65 завершён,
10эпох/32620шагов, best masked Val=.1096410754(epoch3), elapsed1494.0678с.
CPU-проверены last/best SHA, history10/cursor0, конечность и best=maxVal.
Full Mamba обучается epoch4/step11667; parent24492 здоров,error=null.
Завершено3/19голов, Test закрыт; ledger23167.3178с=6.4354/72GPUч.

Проверено22.10.2026 12:53 +05:00: первая пара baseline T65 завершена,
обе головы10эпох/32620шагов. Best masked Val: pointwise.1241014251(epoch7),
Mamba.1154906463(epoch10), разница Mamba-control=-.0086107788; пока улучшения нет.
Это только Val на одном backbone, не Test и не итог трёх пар. Last/best SHA,
конечность весов, history10, best=maxVal и optimizer CPU-проверены.
Измеренные времена pointwise5762.97с/Mamba9652.34с. Full pointwise уже epoch6,
parent24492 здоров, stderr пустой. Завершено2/19голов; ledger21367.049с=5.9353/72ч.

Проверено22.10.2026 10:23 +05:00: первая pointwise-голова baseline T65
завершила10эпох/32620шагов; last/best SHA и best по Val CPU-проверены.
Best masked Val=.1241014251,epoch7; измеренное время5762.97с, Test не оценивался.
Парная Mamba baseline T65 обучается epoch2/step3882; checkpoint3262/epoch1
прочитан:60Adam state, конечные веса. Parent24492 здоров, error=null.
В stderr Mamba только предупреждение cuBLAS о первичном контексте, не ошибка.
Ledger12364.0799с=3.4345/72ч. Сравнение Mamba с контролем ещё не готово.

Проверено22.10.2026 08:53 +05:00: все3feature-кэша завершены: baseline1024,
Full256,Truncated1792, по288версий. Manifest SHA и связь с frozen best совпали;
reports подтверждают cache_matches_direct, неизменность weights/BN, отсутствие Test.
Первая pointwise-голова baseline T65 обучается epoch3/step8332 из10эпох;
checkpoint8000 CPU-прочитан:2полные эпохи,next_batch1476,16Adam state, веса конечны.
Parent24492 здоров, stderr пустой, Test не открыт. Ledger6959.544с=1.9332/72ч.

Проверено22.10.2026 08:23 +05:00: все3базы завершены, каждая5эпох/17300шагов,
best checkpoint закреплены в frozen_registry.json. CPU-проверены last/best SHA,
history5 и выбор best по максимуму Val: baseline.1580816997(epoch4),
Full.1574982824(epoch1),Truncated.1469395232(epoch4). Это masked Val, не Test.
Готовы feature-кэши baseline1024 и Full256: по288версий, reports complete,
cache_matches_direct=True,frozen_weights_bn_unchanged=True,test_evaluated=False.
Truncated1792 извлекается, parent24492 здоров, ошибка null, stderr пустой.
Ledger5161.779с=1.4338/72GPUч; после кэша очередь сама перейдёт к парным головам.

Проверено22.10.2026 07:53 +05:00: завершены2/3баз: TabCNNBaseline и
FullFrequencyUNet, у обеих last5эпох/step17300/next_batch0/history5.
Best Val macro-item active F1 baseline=.1580816997, Full=.1574982824;
это только masked Val, не Test и не итог сравнения Mamba. Last/best SHA,
конечность весов и Adam state CPU-проверены, original pinned code SHA совпали.
TruncatedFrequencyUNet продолжает epoch2/step4109, parent24492 здоров,
новые stderr пустые. GPU ledger3367.1769с=.9353/72ч. GPU-работу не дублировать,
код/данные/config не менять; после3баз очередь сама закрепит best и извлечёт признаки.

Проверено22.10.2026 07:22 +05:00: resume успешен, parent PID24492,
baseline epoch5/step16459; новый checkpoint step16000/next_batch2160 CPU-прочитан,
24Adam state и конечные веса подтверждены. Ошибка null, свежий heartbeat,
stderr нового launcher пустой. goat-mamba снова ACTIVE каждые30мин,
prompt обновлён на supervision_resume; u-net-linknet остаётся PAUSED.

Актуально22.10.2026 07:21 +05:00: по просьбе Лизы работа продолжена.
Новый entrypoint: .venv/Scripts/python.exe -u -m
goat_stage.training.supervision_resume --resume. Он регистрирует отдельное
операционное расширение supervision_extension_v1.json и меняет только binding
JSON-reader Windows-supervisor: FILE_SHARE_DELETE и bounded retry PermissionError/
временного FileNotFoundError при DrvFS rename. Старые queue_driver, launcher,
GPUworker, engine, backend, config и научная identity НЕ редактировались.
Все исходные SHA проверяются; checkpoint/request/manifest остаются прежними.
61тест успешен; реальная проверка WSLwriter/Windowsreader:1000записей,
10337чтений, конечныйstep999,16.09с. Прогресс возобновляется с checkpoint15000,
не с нуля, расход72ч не сброшен. До проверки нового PID/прогресса это только запуск.
Историческая пауза ниже больше не требует остановки после здорового resume.

Актуально22.10.2026 00:31 +05:00: очередь v3 остановилась00:20 из-за
повторного Windows/WSL PermissionError, теперь при ЧТЕНИИ progress.json
родителем task_launcher_graphs.py:48 через common.read. Worker stderr пустой;
supervisor завершил зависимый worker. Ledger неактивен,1464.8363с=0.4069/72ч.
Last checkpoint CPU-прочитан weights_only:4полные эпохи, текущая5-я,
next_batch1160,global_step15000,24Adam state, конечные веса. Лучший ValF1=.1580817.
Последний статус step15028 не является сохранённым checkpoint, использовать15000.
Это повторный сбой транспорта статуса, не порча модели/данных. По контракту
goat-mamba PAUSED; слепого resume/переобучения и обхода code identity не было.
Нужно отдельно исправить чтение supervisor и зарегистрировать совместимый
операционный переход с тестами; текущие pinned-файлы/checkpoint не изменены.
Ни одна база пока не завершила все5эпох; Test закрыт, прежний GuitarSet не запускать.

Актуально 22.10.2026 00:03 +05:00: masked_v5 допущен. Backend
official_reference_graphs (официальная Mamba-1, отдельная WSL) прошёл CUDA
forward/gradient parity, три побитовых повтора и exact CUDA resume с Adam/Dropout.
Пилоты дали прогноз38.7066GPUч с30% запасом и часом оценки <66ч; предел72ч.
Основная очередь стартовала21октября23:59. Проверка первого checkpoint выявила
ошибку безопасного чтения TorchVersion; штатная остановка step2071, частичный
training_graphs_v1 сохранён. Версия теперь обычная str;54CPUтеста и WSL regression
успешны. Исправленная очередь отдельно зарегистрирована в training_graphs_v2,
базы с нуля, без переноса checkpoint под изменённый code identity. Расход первой
попытки остаётся в gpu_budget_72h.json. Старые pinned-модули не менялись.
Entrypoint: .venv/Scripts/python.exe -u -m goat_stage.training.queue_driver.
Монитор: monitors/goat_mamba/queue/status.json и http://127.0.0.1:8765.
Новый heartbeat goat-mamba ACTIVE каждые30мин, u-net-linknet остаётся PAUSED.
Всего3базы+19голов; после compute_complete нужны аудит, отчёт и PDF/PNG QA.
Ниже сохранены исторические состояния подготовки.

Уточнение00:04: v2 завершился на step201 из-за transient DrvFS PermissionError
при замене progress.json, одновременно читаемого Windows-монитором. Добавлен
отдельный ограниченный retry только JSON-записи, постоянная ошибка пробрасывается.
56тестов успешны. Актуальна новая регистрация training_graphs_v3, старт00:04;
v1/v2 сохранены отдельно, их checkpoint не переиспользуются, бюджет общий72ч.

Обновление21.10.2026 22:49 +05:00: Лиза попросила продолжать обработку без
ограничения временем сессии, затем ЯВНО разрешила маски с отчётом покрытия.
Актуальная ревизия masked_v5, правила goat_stage/MASK_AMENDMENT.md.
Исходный карантин ниже теперь исторический. Готовы36Train/9Val/3Test,
покрытие string-frame меток48.39%/36.03%/30.12%; Test118/152/166 из7player1.
Все1032 реальныхWAV декодированы, exactPCM/score-компоненты сгруппированы;
Log-Mel288 допущенных версий готов. Это ограниченный masked-опыт, не полныйGOAT.
44 CPU-теста прошли, включая точный committed-batch resume с Adam/Dropout.
Новый код обучения/последовательностей/заморозки отдельно; WSL Ubuntu создана,
ставится отдельный PyTorch/Mamba-1. CUDA-пилоты/допуск66ч ещё не получены.
После фактического старта создать отдельный30мин GOAT heartbeat по просьбе Лизы;
здоровую очередь не останавливать из-за лимитов сессии. Прежнюю GuitarSet не запускать.

21.10.2026 22:12 +05:00: Лиза утвердила отдельный GOAT-план и попросила
запустить монитор. Это новое разрешение заменяет исторический запрет GOAT ниже,
но НЕ возобновляет завершённую очередь GuitarSet и u-net-linknet.
Новый опыт goat_mamba_20261021: три базы с нуля, затем замороженные признаки,
парные pointwise/BiMamba-1 головы и ограниченный поиск по утверждённому протоколу.
Полный протокол и статус реализации: goat_stage/README.md, config.json.
Отдельный предел72 активных GPU-часа, допуск66ч с30% запасом; прежний бюджет
не переносится. Исходные pinned-модули, данные и прежние результаты сохранены.

Реализован наблюдаемый CPU-допуск: parser dependencies отдельно от .venv,
регистрация SHA, ZIP/CRC и безопасная распаковка с receipts, проверка GP↔MIDI,
карантин целого исполнения, streaming decode и отдельные monitor/logs.
15 тестов допуска пройдены. Предварительно4/172 исполнения проходят консервативный
конвертер; Test0/7, поэтому обучение НЕ допущено. Это ограничение проверенного
сопоставления, не доказательство порчи GOAT.
Итог22:16: CRC всех2039 извлечённых файлов успешен,16.2ГБ;24WAV четырёх кандидатов
полностью декодированы. Два PNG-примера просмотрены. data_admission.json admitted=false:
Test0/7. Отчёт goat/goat_mamba_20261021/admission_review/REPORT.md внеGit.
Подготовка завершена, научная очередь остановлена на допуске; автоматические повторы
не созданы. Требуется проверенное сопоставление GP/fine-aligned MIDI; маскирование
dead/неоднозначных кадров или изменение карантина отдельно согласовать с Лизой.
GPU-пилоты/обучение/Mamba-окружение ещё не запущены; GPU-расход0/72ч.
Монитор8765 работает; при отказе допуска не заменять fine-aligned MIDI,
не угадывать струны и не ослаблять карантин без отдельного решения.

## Очередь Завершена: 19 Октября 21:49

real_audio_20261018: все36 обучений завершены в21:16, внешние оценки и очередь
завершены в21:24. Финальный CPUаудит успешен:72last/best checkpoint,
18SynthTabTest,12новых+6прежнихtransfer,6пилотов,2142outertrackreceipts;
36best закреплены до первогоouterreceipt. Bootstrap1000seed42 и pooledconfusion
совпали при независимом пересчёте из готовых результатов, без inference.
Все25страниц11PDF проверены:9прежних ранее,16новых сейчас; минимум11пт,
pdf_checks.json закрыты только после визуального просмотра всехPNG.
Итог внеGit: weekly/real_audio_20261018/FINAL_SUMMARY.md и final_audit/audit.json.
Три режима разделены: SynthTabTest U-Net++meanF1=.5426; перенос baseline=.3256;
обучениеGuitarSet Full=.7170, U-Net++=.7167, baseline=.6993.
Full предпочтительнее U-Net++ при почти равном качестве: среднее время обучения
37.6 против44.5мин в этой очереди. Одинseed/6исполнителей/повторные композиции
ограничивают выводы; не утверждать универсальное превосходство.
Фактический ledger88754.588с=24.65405/45GPUч; parentstatus промежуточный.
Незавершённого в утверждённой очереди нет. Телеметрия завершилась штатно,
9925замеров сохранены. u-net-linknet приостановлена по завершении плана.
Никаких новых обучений/seed/загрузок; GOAT только отдельный будущий протокол.

## Телеметрия GPU: Отдельно От Обучения

19 октября07:36 запущен read-only gpu_peak_monitor.py из внешнего tools-каталога
`D:\DATA\GuitarTabsTranscription\tools`. Каждые5с nvidia-smi читает температуру,
загрузку, память, мощность и вентилятор; samples.jsonl/peaks.json сохраняются в
`D:\DATA\GuitarTabsTranscription\monitors\gpu_telemetry\all`.
Топ5 на каждый показатель, равные значения сохраняют раннее время; это не
непрерывные аппаратные максимумы и не измерения до07:36. Heartbeat1с.
Штатный stop.request, автоматически завершить после остановки/завершения parent
weekly_real_audio или48ч. Телеметрия не запускает CUDA и не меняет power plan.
С07:41 панель8765 работает через отдельный tools/dashboard_gpu.py:
в Подробностях текущие значения, максимумы/время и топ5. Исходные process_monitor.py,
dashboard_ui.py и pinned-код опыта не изменялись. Перезапущен только веб-сервер,
обучающий PID22884 продолжает работу.

## GOAT: Будущий Этап, Не Текущая Очередь

Решение Лизы18 октября23:13 +05:00: текущую проверку GOAT убрать,
продолжать утверждённую очередь GuitarSet. GOAT включён только в дальнейший план.
Автоматизация проверки загрузки goat удалена по просьбе Лизы; не создавать заново.
Не запускать сейчас распаковку, аудит, подготовку признаков, inference или обучение GOAT.

После завершения и отчётности real_audio_20261018 подготовить отдельный проект
протокола GOAT: цель, корректность разметки/строев/выравнивания, группировка всех
версий исполнения, дубли, splits, источники/условия использования, оценка ресурсов.
Возможные направления: перенос замороженных моделей и устойчивость к усилению;
дообучение рассматривать отдельно. Это ещё не утверждённые эксперименты.
До любого вычислительного запуска зафиксировать модели, данные, метрики, бюджет
и критерии остановки; согласовать запуск с Лизой. В действующие45 GPU-часов
GOAT не входит, научный scope и закреплённые файлы текущей очереди не меняются.
Справка для Вали и индекс источников сохранены вне Git в
`D:\DATA\GuitarTabsTranscription\reports\goat_brief_20261018`.

## Недельная Очередь Реального Аудио: 18 Октября

Продление18 октября21:17: Лиза явно разрешила продолжить после сообщения о
прогнозе37.7ч и предложении45ч. Общий предел теперь45 GPU-часов, резерв3ч,
порог допуска42ч. Это НЕ новый научный опыт: все настройки/splits/checkpoint
и регистрация единственного SynthTab Test остаются прежними.
Отдельный weekly_budget_extension.py регистрирует budget_extension45.json,
переносит1824.418с уже использованного времени в gpu_budget_45h.json без обнуления,
проверяет хеши прежнего бюджета/identity/готовых Test/transfer/pilot отчётов.
Исходный gpu_budget.json и pinned-модули не меняются. Завершённые оценки и пилоты
не запускаются повторно. После тестов продолжать36 основных обучений и наружныеfolds.
Точка запуска: `.venv\Scripts\python.exe weekly_extension_resume.py --config
weekly_real_audio_config.json --experiment-id real_audio_20261018`.
Runtimev2 отдельно закреплён в extension45_runtime_v2.json: при чтении готового
identity восстанавливает пути manifest. Исходный extension-код не менялся.
Исторические условия30ч ниже сохранены как первоначальный план, заменены этим продлением.

Подтверждено18 октября21:32: runtimev2 прошёл141 тест за368.653с.
Worker PID22884 обучает TabCNNBaseline/fold00 на CUDA. Last checkpoint CPU-проверен:
global_step1000, next_batch1000, seed42, batch256, guitarset_performer_v1,
24 состояния Adam, RNG сохранён, все веса конечны. Допуск: прогноз37.7038ч +
уже учтённые0.7175ч укладываются в42ч. Очередь продолжает36 запусков последовательно.

22:12: завершено1/36 основных обучений, TabCNNBaseline/fold00: last epoch5,
step8885, history5, best Val F1=.7265338 на эпохе5. SHA/Adam/конечность проверены,
график просмотрен. Это Val одного fold, не итоговый Test и не рейтинг моделей.
23:13: готово2/36. FullFrequencyUNet/fold00 last epoch5/step8885,
best эпоха1/step1777, Val F1=.7432392. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны; график просмотрен. Train loss падает,
Val loss растёт; бюджет/настройки не менять по промежуточному Val.
23:42: готово3/36. TruncatedFrequencyUNet/fold00 last=best epoch5/step8885,
Val F1=.6909583. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября00:12: готово4/36. Additive/fold00 last epoch5/step8885,
best epoch2/step3554, ValF1=.7354111. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны, график просмотрен.
19 октября01:12: готово5/36. U-Net++/fold00 last epoch5/step8885,
best epoch4/step7108, ValF1=.7384181. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны, график просмотрен.
19 октября01:42: готово6/36, все шесть моделей fold00 завершены.
LinkNet last epoch5/step8885, best epoch4/step7108, ValF1=.7312605;
оба checkpoint CPU-проверены, SHA/Adam/конечность/history корректны,
график просмотрен.
19 октября02:44: готово7/36. Baseline/fold01 last=best epoch5/step8830,
ValF1=.7151583. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября03:12: готово8/36. Full/fold01 last=best epoch5/step8830,
ValF1=.7335945. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября03:42: готово9/36. Truncated/fold01 last=best epoch5/step8830,
ValF1=.6602727. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября04:12: готово10/36. Additive/fold01 last=best epoch5/step8830,
ValF1=.7220637. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября05:12: готово11/36. U-Net++/fold01 last=best epoch5/step8830,
ValF1=.7424717. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября05:42: готово12/36, обучение всех моделей fold00/01 завершено.
LinkNet/fold01 last=best epoch5/step8830, ValF1=.7306818; оба checkpoint
CPU-проверены, SHA/Adam/конечность/history корректны, график просмотрен.
19 октября06:12: готово13/36. Baseline/fold02 last=best epoch5/step8830,
ValF1=.7065918. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября07:12: готово14/36. Full/fold02 last=best epoch5/step8830,
ValF1=.7328402. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября07:42: готово15/36. Truncated/fold02 last=best epoch5/step8830,
ValF1=.6425524. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября08:12: готово16/36. Additive/fold02 last=best epoch5/step8830,
ValF1=.7263396. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября09:12: готово17/36. U-Net++/fold02 last=best epoch5/step8830,
ValF1=.7380939. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября09:42: готово18/36, обучение всех моделей fold00/01/02 завершено.
LinkNet/fold02 last=best epoch5/step8830, ValF1=.7293156; оба checkpoint
CPU-проверены, SHA/Adam/конечность/history корректны, график просмотрен.
19 октября10:12: готово19/36. Baseline/fold03 last=best epoch5/step8880,
ValF1=.7049637. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября11:12: готово20/36. Full/fold03 last=best epoch5/step8880,
ValF1=.7149740. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября11:42: готово21/36. Truncated/fold03 last epoch5/step8880,
best epoch4/step7104, ValF1=.6417982. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны, график просмотрен.
19 октября12:12: готово22/36. Additive/fold03 last epoch5/step8880,
best epoch2/step3552, ValF1=.7074985. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны, график просмотрен.
19 октября12:43: готово23/36. U-Net++/fold03 last=best epoch5/step8880,
ValF1=.7194487. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября13:42: готово24/36, обучение всех моделей fold00–03 завершено.
LinkNet/fold03 last epoch5/step8880, best epoch2/step3552, ValF1=.7129741;
оба checkpoint CPU-проверены, SHA/Adam/конечность/history корректны,
график просмотрен.
19 октября14:12: готово25/36. Baseline/fold04 last=best epoch5/step8880,
ValF1=.6770314. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен.
19 октября14:42: готово26/36. Full/fold04 last epoch5/step8880,
best epoch1/step1776, ValF1=.6938614. Оба checkpoint CPU-проверены,
SHA/Adam/конечность/history корректны, график просмотрен.
19 октября15:42: готово27/36. Truncated/fold04 last=best epoch5/step8880,
ValF1=.6228895. Оба checkpoint CPU-проверены, SHA/Adam/конечность/history
корректны, график просмотрен. Additive/fold04 epoch4 работает под PID22884;
бюджет около18.99/45ч.
19 октября16:12: готово28/36. Additive/fold04 last epoch5/step8880,
best epoch2/step3552, ValF1=.6888515. Оба checkpoint CPU-проверены:
28 состояний Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. U-Net++/fold04 продолжает работу под PID22884;
бюджет около19.49/45ч. Настройки по промежуточному Val не менялись.
19 октября16:42: готово29/36. U-Net++/fold04 last epoch5/step8880,
best epoch2/step3552, ValF1=.7005533. Оба checkpoint CPU-проверены:
104 состояния Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. LinkNet/fold04 работает под PID22884;
бюджет около19.98/45ч. Настройки по промежуточному Val не менялись.
19 октября17:42: готово30/36, все модели fold00–04 обучены.
LinkNet/fold04 last epoch5/step8880, best epoch4/step7104, ValF1=.6829993.
Оба checkpoint CPU-проверены:87 состояний Adam, LR=.0003/WD0,
SHA/конечность/history корректны, график просмотрен.
Baseline/fold05 работает под PID22884; бюджет около20.98/45ч.
Наружный Test остаётся закрытым до закрепления всех36best.
19 октября18:12: готово31/36. Baseline/fold05 last epoch5/step8885,
best epoch1/step1777, ValF1=.7050895. Оба checkpoint CPU-проверены:
24 состояния Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. Full/fold05 работает под PID22884;
бюджет около21.48/45ч. Настройки по промежуточному Val не менялись.
19 октября18:42: готово32/36. Full/fold05 last epoch5/step8885,
best epoch1/step1777, ValF1=.7068931. Оба checkpoint CPU-проверены:
42 состояния Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. Truncated/fold05 работает под PID22884;
бюджет около21.98/45ч. Настройки по промежуточному Val не менялись.
19 октября19:12: готово33/36. Truncated/fold05 last=best epoch5/step8885,
ValF1=.6365979. Оба checkpoint CPU-проверены:24 состояния Adam,
LR=.0003/WD0, SHA/конечность/history корректны, график просмотрен.
Additive/fold05 работает под PID22884; бюджет около22.48/45ч.
Настройки по промежуточному Val не менялись; наружныйTest ещё закрыт.
19 октября20:12: готово34/36. Additive/fold05 last epoch5/step8885,
best epoch1/step1777, ValF1=.6881417. Оба checkpoint CPU-проверены:
28 состояний Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. U-Net++/fold05 работает под PID22884;
бюджет около23.48/45ч. Настройки по промежуточному Val не менялись.
19 октября20:42: готово35/36. U-Net++/fold05 last epoch5/step8885,
best epoch1/step1777, ValF1=.7061089. Оба checkpoint CPU-проверены:
104 состояния Adam, LR=.0003/WD0, SHA/конечность/history корректны,
график просмотрен. Последняя модель LinkNet/fold05 работает под PID22884;
бюджет около23.98/45ч. НаружныйTest ещё закрыт до закрепления всех36best.
Телеметрия GPU работает независимо.
Число шагов зависит от Train данногоfold.
Дополнительных экспериментов и GOAT не запускать; внешнийTest закрыт
до закрепления всех36best. Val одного исполнителя не является итоговым рейтингом.

Новый явный запуск Лизы заменяет прежнюю остановку после Dev-отчёта.
ID `real_audio_20261018`, результаты вне Git: `D:\DATA\GuitarTabsTranscription\weekly\real_audio_20261018`.
Жёсткий общий бюджет30ч активных GPU-этапов; пользовательские паузы/сон не входят.
Порядок: полный suite → закрепление18 best → финальный Dev Test → перенос12
недостающих seed43/44 на GuitarSet →6 пилотов →36 обучений → наружные folds →отчёт.
Все18 best выбраны только по прежнему Dev Val, SHA закрепляются до открытия Test.
Повтор final Test - только resume того же зарегистрированного протокола/receipt,
не новый подбор; по его результатам SynthTab-архитектуры/настройки не менять.

GuitarSet:357 записей/680553 кадров,3 карантинные остаются вне эксперимента.
Fold i: Test исполнитель i, Val следующий по циклу00–05, Train четыре остальных.
Исходные composition IDs сохраняются: композиции пересекаются, это НЕ проверка новых пьес.
Декодированный PCM проверяется на точные дубли; при пересечении частей исключаются
все записи компоненты данного fold, исходники не удаляются. Протокол/исключения закреплены.
Train: шесть архитектур с новых весов, seed42, AdamLR=.0003 WD0, batch256 FP32,
5полных эпох, context1/silence_weight=.1, безAMP/scheduler/early stopping.
Last1000шагов/300с/послеэпохи/остановки; best только по Val. Все36 best закрепить
ДО первой оценки наружного fold Test. Основной критерий - meanF1 шести исполнителей;
дополнительно pooled/postring/error counts и парный bootstrap1000/seed42.
Один seed/шесть исполнителей явно ограничивают выводы.

Оценки: подготовка2–4ч, DevTest15–45минGPU, перенос30–60минGPU,
пилоты30–60минGPU,36обучений18–24чGPU, отчёты1–3чCPU. После пилотов прогноз
с запасом30% и часом для наружной оценки должен уложиться в27ч вместе с уже
потраченным GPU-временем, оставляя3ч резерва. Иначе основное обучение не начинать,
сообщить, бюджет/модели/эпохи молча не сокращать.

CLI/launcher: weekly_real_audio, dev_final_evaluate, guitarset_transfer_complete,
guitarset_cv_pilot, guitarset_cv_train; отдельный weekly_real_audio_config.json.
Монитор8765, отдельные status/events/stdout/stderr/heartbeat1с, однаCUDA-блокировка,
RAM6ГиБ/процесс, mmap2ГиБ/шарды1ГиБ, диск100ГиБ, execution request от автосна.
Результаты и JSON/PNG/WAV/Markdown/PDF11пт сохранять внеGit, всеPDFстраницы просмотреть.
Исторические результаты не перезаписывать; старый train_model по умолчанию
сохраняет строгую композиционную проверку и прежний checkpoint-контракт.

- [x] Реализованы отдельный runner, протокол исполнителей и бюджет с resume.
- [x] Целевые CPU-тесты5/5: splits/дубли/порядок/точноеresume/завершённыйno-op/бюджет/bootstrap.
- [x] Полный suite137/137 (344.478с), регистрация18 best и реальный inference подтверждены.
- [x] Финальный SynthTab Test18/18:203763 кадра каждой модели, report complete;
  PDF4 страницы визуально просмотрены, шрифт11пт. По Test модели не перенастраивать.
- [x] Dev Test18, перенос12 и пилоты6 завершены; PDFtransfer3/PDFpilot2 страницы просмотрены.
- [ ] Бюджетный допуск НЕ получен: прогноз37.7038ч на36 обучений/оценку,
  уже использовано0.5068чGPU. 18 октября21:07 очередь штатно остановилась ДО
  основного GuitarSet-обучения, автоматизацияPAUSED. Это ожидаемый отказ бюджета,
  не ошибка данных/модели. Нужен новый выбор Лизы: оставить паузу или согласовать
  больший предел (ориентир45ч сохраняет3ч резерв).30ч автоматически не увеличивать,
  модели/эпохи молча не сокращать; регистрацию финального Test/receipts сохранить.
- [ ] Обучения36, замороженные наружные folds и итоговый аудит/отчёт.

## Текущий этап: SynthTab Dev (2026-10-12)

По согласованию с Лизой и Валей сначала готовим официальный Dev Set,
а не запускаем большой эксперимент на Full. Источник:
https://rochester.app.box.com/v/SynthTab-Dev. Архив SynthTab_Dev.zip:
822 158 849 байт; SHA-1 a2235f2c8eedc2bfa9355dc93428df161675ae44.
Dev хранится отдельно в D:\DATA\GuitarTabsTranscription\dev.
Сбалансированность проверяем по эмпирической разметке, не предполагаем.

- [x] Завершить загрузку, CRC, декодирование и проверку JAMS.
- [x] Завершить аудит точных дублей Dev/Full без изменения Full splits.
- [x] Подготовить отдельные labels/features/manifest и статистику.
- [x] Создать отчет вчерашних замеров и PNG вне Git.
- [x] Добавить экспорт графиков после эпох и фиксированных Val feature maps.
- [ ] После подготовки согласовать бюджет обучения четырех моделей на Dev.

Команды: `.\start_process.ps1 -Task dev` и `.\start_process.ps1 -Task report`.
Мониторы download/extract/verify/dev_audit/prepare/dev_statistics видны
по адресу http://127.0.0.1:8765; обучение эти команды не запускают.
Повторная подготовка переиспользует завершенные треки с проверкой источников.
Отказы исключают целые записи, но отсутствующая/неоднозначная JAMS или
CRC/декодирование останавливают процесс с ошибкой.

Отчёт: D:\DATA\GuitarTabsTranscription\reports\diagnostics_17f2895a45c4\REPORT.md.
Индекс картинок: INDEX.md и index.json в том же каталоге.
Упаковка заняла 319.14 с; измеряемые проходы четырех моделей сократились
с 439.55 до 171.71 с относительно validated. Старые прогнозы Full ненадежны.
Настройки batch/AMP и загрузчик основного обучения не изменены автоматически.

Для будущего Dev-обучения конфигурация может задавать `artifact_examples`
путем к dev/validation_examples.json: один и тот же набор звучащих Val-кадров
для всех моделей, карты до обучения и после эпох. Текущий callback сохраняет
Train/Val loss, active F1 и общий график сравнения под artifacts вне Git.
Ниже прежний план Full оставлен как последующий этап, не команда на запуск.

Подготовка Dev завершена: все 171 FLAC целостны; 168 записей допустимы.
Две семиструнные отклонены; Fuel - Hemmorage без JAMS исключен целиком
по явному разрешению Лизы. Допустимое аудио: 8.784 ч; кэш около 1.973 ГиБ.
Train: 134 записи, 132 группы, 1 572 472 кадра; Val: 17 записей/групп,
200 261 кадр; Test: 17 записей/групп, 203 763 кадра. Пересечений групп
между splits нет. В аудите 63 компонента совпадений Dev/Full,
конфликтов существующих splits нет; Full не менялся.
Тишина занимает 76.93% позиций струна/кадр: набор не равномерно
сбалансирован по нашим 26 классам. На диске после подготовки около 330 ГиБ.
Отчет Dev: dev/DEV_REPORT.md, статистика: dev/statistics.json,
неактивная конфигурация: dev/training_config.proposed.json.
В budget.json сохранена только иллюстративная экстраполяция времени Train
из Les Paul; это не замер Dev и не обещание срока обучения.

Постоянный рабочий документ. Последнее обновление: 2026-10-11, +05:00.
Обновлять чек-листы после реальных этапов вместе с PROJECT_LOG.md.
Создание инструментов **не означает**, что чанк проверен или модель обучена.

Последний запуск: 2026-10-11 17:05 +05:00 начата полная проверка первого чанка.
Первый старт остановился из-за неверного extraction_root; исправлено на
D:/DATA/SynthTab_Full/current_chunk/electric_clean. Все 27 297 путей найдены;
повторная проверка завершена в 17:21:11, длительность 15 мин 33 с.
CRC всех 27 297 файлов и полное декодирование 4 554 FLAC прошли.
Для разметки допущены 4 517 FLAC, отклонены 37. Причины рассмотрены:
14 семиструнных записей, 13 с ладами выше 24, 7 с выходом за карту темпа,
3 с конфликтующими ладами. Подмножество явно разрешено без исправления нот.
Подробности: [DATA_REVIEW.md](DATA_REVIEW.md). Объединены 123 кластера точных
дублей (131 alias); внешний отчет закреплен SHA-256 в конфигурации.
Подготовка первого чанка завершена в 17:57:51 +05:00: manifest.complete=true,
все 4 517 записей сохранены. Проверка второго завершена в 18:05:49:
4 554 FLAC целостны, 4 517 допустимы, 37 отказов требуют отдельного разбора.
В 18:06 начата фоновая загрузка акустического luthier_pick_part1 с докачкой
и финальной SHA-1-проверкой. Пилот и основное обучение не запускались.

## Цель и фиксированные условия

На каждом чанке обучать последовательно:
`TabCNNBaseline → FullFrequencyUNet → TruncatedFrequencyUNet → AdditiveFrequencyEncoder`.
Только после четырех завершенных этапов переходить к следующему чанку.
У каждой архитектуры независимые веса, Adam state и история; между моделями переносов нет.

Первый эксперимент: CUDA, context_frames=1, seed=42, Adam lr=0.001,
batch_size=256, silence_weight=0.1, пять эпох на модель и чанк, без AMP/scheduler.
Пилот уменьшает общий batch вдвое при CUDA OOM и повторяет все четыре модели.
Выбранное значение сохраняется в pilot_result.json; основная очередь его не меняет.
Модель на первом чанке инициализируется заново; пилотные веса не используются.

## Данные и очередь

| Порядок | Чанк | Состояние |
| --- | --- | --- |
| 1 | electric_clean/lespaul_clean_both | Подготовка завершена, 4 517 записей; 37 отказов рассмотрены |
| 2 | electric_clean/peregrine_clean_neck | Распаковка и полная проверка завершены; 37 отказов требуют разбора перед подготовкой |
| 3 | acoustic/luthier_pick/part_1_-_1_to_B_C.zip | Загрузка запущена; точный размер 28 099 727 486 байт; обучение чанка пока выключено |
| 4 | electric_distortion/semihollow_clean_finger.zip | найден в официальном Box, 36 GB; загрузка выключена до точного бюджета |

Первый ZIP: 31 485 867 801 байт. Предварительно найдены 27 297 файлов,
4 554 FLAC; размеры совпали с центральным каталогом ZIP, JAMS сопоставлены.
Это **не проверка CRC или декодирования**. Для 14 файлов двух треков Windows
заменила `?` на `_`: verify/extract сохраняют явную name_mapping.json,
коллизии имен (включая регистр) отклоняются, неоднозначные соответствия запрещены.
Второй ZIP: 31 791 118 095 байт, предварительно 4 554 FLAC.

Акустический ZIP: 28 099 727 486 байт, SHA-1
64f3785c16e16897bee6cbed75a45f93f05f8b40, Box version 1640729562009.
Удаленный каталог ZIP проверен через HTTP Range: 18 292 файла, 2 797 FLAC,
28 093 737 674 байта после распаковки. Бюджет будущего кэша пока консервативный:
150 ГиБ, временных файлов 8 ГиБ, незавершенной очереди 55 ГиБ. Это не оценка
по длительности: после проверки аудио пересчитать по фактическим длительностям.
С резервом 100 ГиБ суммарно требуется около 365,3 ГиБ свободного места;
перед загрузкой доступно 482,5 ГиБ. Запущена только загрузка, без распаковки.

Box не возвращает ETag/Last-Modified для этого файла. Специальный provider
public_box перед каждым запуском проверяет размер, версию и SHA-1 по официальной
странице, затем требует точный Content-Range и проверяет SHA-1 всего ZIP до
публикации окончательного файла. Для прочих источников требование ETag/Last-Modified
при докачке сохранено. Краткоживущие токены не нужны и не записываются.

Исходники остаются в D:/DATA/SynthTab_Full. Новые manifest, кэш, отчеты, логи,
checkpoint и результаты: D:/DATA/GuitarTabsTranscription.
Все команды используют независимую D:/GuitarTabsTranscription/.venv.

Официальный источник: [SynthTab README](https://github.com/yongyizang/SynthTab),
[официальный каталог UR Box](https://rochester.app.box.com/v/SynthTab-Full).
Перед каждой новой загрузкой подтвердить точное имя, размер, доступность,
прямой HTTPS URL и дату проверки. В training_config.json заполнить source:
verified=true, url, size_bytes, required_extra_bytes (распаковка + кэш + временные
файлы), official_page. Пока этих данных нет, download отказывается запускаться.
URL с временными токенами не публиковать в Git: использовать внешнюю копию config.
Проверка каталога 2026-10-11 уточнила имя акустического архива: **без последнего
подчеркивания** перед .zip, в отличие от предварительного плана.
[Карточка акустического файла](https://rochester.app.box.com/v/SynthTab-Full/file/1494595988409).
[Карточка distortion-файла](https://rochester.app.box.com/v/SynthTab-Full/file/1491556146720).
Размеры в интерфейсе Box округлены; точный size_bytes и прямой URL нужно получить
при подготовке загрузки, а не подменять округленным числом.

## Дисковый бюджет

Исходная оценка свободного места: 563 ГиБ; перед этапом измерять заново.
Резерв не меньше 100 ГиБ. Для первого чанка ожидается около 48,5 ГиБ features
и 2,3 ГиБ labels. ZIP и распаковка уже занимают место и не удаляются.
Оценка кэша: сумма кадров × (256 × 4 + 6 × 8) байт, шаг 16 мс.
Проверка декодирует FLAC потоково и возвращает более точную оценку в verification.json.
Перед загрузкой учитывать оставшийся ZIP, распаковку, кэш и временные файлы;
перед preprocessing учитывать еще не подготовленные треки. Временный спектр
одного длинного трека может потребовать дополнительную RAM и место на диске.
Загружать один архив за раз; при нехватке места остановиться, ничего не удалять.

## Команды

Рабочая папка: D:/GuitarTabsTranscription. PowerShell:

```powershell
Set-Location D:\GuitarTabsTranscription
./start_process.ps1 -Task dashboard
# Отдельное действие после подготовки инструментов:
./start_process.ps1 -Task verify -Chunk lespaul_clean_both
```

Монитор: http://127.0.0.1:8765. Закрытие вкладки не останавливает процесс.
Скрипт запускает скрытый независимый процесс, выводит PID и путь к логам.
Если порт занят, `-Task dashboard -Port 8766`.
Без фонового запуска: `.\.venv\Scripts\python.exe experiment_runner.py verify --chunk lespaul_clean_both`.

### Проверка и подготовка первого чанка

- [x] Проверены предварительные количество, размеры и соответствие JAMS.
- [x] Выполнена полная CRC-проверка ZIP и каждого распакованного файла.
- [x] Каждый FLAC полностью декодирован; число кадров совпало, значения конечны.
- [x] Прочитан monitors/verify/lespaul_clean_both/verification.json и таблица имен.
- [x] Рассмотрены причины отказа JAMS; полный чанк и допустимое подмножество учтены отдельно.
- [x] Точные дубликаты объединены через закрепленный group_aliases_review до подготовки.
- [x] Проверен дисковый бюджет: 563,1 ГиБ свободно, кэш 50,32 ГиБ, резерв 100 ГиБ.
- [x] Завершен preprocessing (2026-10-11 17:57:51 +05:00, 4 517 записей).

```powershell
./start_process.ps1 -Task prepare -Chunk lespaul_clean_both
```

Ноты выше 24, конфликтующие лады на струне и неверная карта темпа не исправляются
молча. verification.json содержит rejected; manifest сохраняет skipped.
После просмотра отказов явно разрешить подмножество через
accept_rejected_annotations=true для соответствующего чанка.
Отсутствующая JAMS, поврежденный ZIP/FLAC или неверный CRC останавливают этап.

Manifest сохраняется атомарно после каждого трека. Повторный prepare проверяет
идентичности источников и уже сохраненную разметку, использует существующий кэш.
Изменение источников/aliases требует отдельного output, а не подмены старого этапа.
Разметка [T,6], струны 6→1, лады 0–24/тишина25; временная сетка не меняется.
Splits 80/10/10: SHA-256(seed42, group_id), все варианты композиции в одном split.
Очередь дополнительно проверяет отсутствие межчанковой утечки групп.

### Второй чанк и последующие

```powershell
./start_process.ps1 -Task ingest -Chunk peregrine_clean_neck
# После успешной проверки и разбора отказов:
./start_process.ps1 -Task prepare -Chunk peregrine_clean_neck
# Только после подтверждения source и полного бюджета:
./start_process.ps1 -Task download -Chunk luthier_pick_part1
./start_process.ps1 -Task extract -Chunk luthier_pick_part1
./start_process.ps1 -Task verify -Chunk luthier_pick_part1
./start_process.ps1 -Task prepare -Chunk luthier_pick_part1
```

extract повторно использует файлы только после CRC-сравнения; новые файлы
публикует атомарно после успешного чтения ZIP. Незавершенный файл не считается готовым.
download докачивает .part через Range/If-Range; без сохраненного ETag или
Last-Modified либо при изменении источника отказывается дописывать файл.
После загрузки CRC и полное декодирование все равно обязательны.
Будущие чанки включать через enabled=true **до пилота и фиксации очереди**.
Чтобы добавить чанк позднее, оформить новый согласованный эксперимент/config;
не редактировать подписи уже выполняющегося эксперимента.

### Пилот и основная очередь

- [ ] Все enabled manifests завершены; отказы рассмотрены и явно разрешены.
- [ ] На первых 16 Train-группах и 8 Val-группах выполнен пилот четырех моделей.
- [ ] Использовано не больше 32 768 / 8 192 кадров; выбор детерминированный, Test не использован.
- [ ] Проверены конечность loss/градиентов, GPU память, скорость и resume.
- [ ] Прочитан pilot_result.json: общий batch и оценка времени пяти эпох каждой модели.
- [ ] Очередь/config зафиксированы, разрешено основное обучение отдельной командой.

```powershell
./start_process.ps1 -Task pilot
./start_process.ps1 -Task queue
```

Пилот останавливается после первого сохраненного шага, возобновляется до конца
короткой эпохи и дополнительно проверяет загрузку завершенного checkpoint.
Точное восстановление посреди эпохи проверяется автоматическими CPU-тестами для
всех четырех моделей, включая Dropout, BatchNorm, optimizer и историю.
Прогноз времени грубый: экстраполяция пилота, не обещание длительности.
Изменения config/первого Train-набора после пилота отклоняются.
Блокировки workflow_locks разрешают обработку разных чанков параллельно,
но запрещают два процесса на одном чанке. Пилот, обучение и итоговая оценка
эксклюзивны относительно всех workflows. Регистрация атомарна через OS file lock;
устаревший workflow.lock поддерживается, уже работающий процесс не перезапускается.
ingest держит блокировку одного чанка от распаковки до конца проверки; у каждого
этапа собственные status/events/stdout/stderr. Ошибка или штатная остановка
прерывают цепочку, создание обучающего manifest и обучение автоматически не запускаются.
Остановка всей цепочки: monitor-dir `monitors/ingest/peregrine_clean_neck`.

### Checkpoint и переходы

Пути: runs/<Model>/<chunk>/last_checkpoint.pt, best_checkpoint.pt, history.json.
История каждого этапа отдельна. last переносится на следующий чанк, best — нет.
Переход требует завершенных пяти эпох предыдущего этапа и нулевого cursor.
Переносятся веса, Adam, global_step и RNG; local epoch/cursor/history сбрасываются.
Новый checkpoint содержит подпись нового датасета и SHA-256 parent-файла.
Обычный resume не отключает проверки несовместимости датасета, модели и параметров.

Основной runner сохраняет каждые 1000 шагов или 300 секунд, по первому порогу;
также в начале, после эпохи и при штатной остановке. train_model API по умолчанию
по-прежнему сохраняет каждый батч. При аварии незаписанные шаги переигрываются
от последнего checkpoint; предыдущий файл сохраняется при ошибке атомарной записи.
Ошибки записи, данных и диска останавливают очередь, этапы не пропускаются.

После эпохи отдельно записываются validation текущего чанка и anchor_validation
на фиксированном Val первого чанка. Метрики разных наборов не смешиваются.
best определяется active_f1 текущего Val. Test не участвует в выборе весов.

### Остановка и возобновление

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\queue\all
# После остановки повторить ту же команду:
./start_process.ps1 -Task queue
```

Для verify/prepare/download передать их конкретный monitor-dir.
Обучение завершает текущий батч и сохраняет состояние; валидация прерывается
после текущего батча с сохранением тренировочного cursor.
При новом запуске собственный stop.request сбрасывается. Завершенные stages
восстанавливаются без повторного обучения, затем выполняется следующий этап.
Сон компьютера приостанавливает локальные процессы; ETA пересчитывается после пробуждения.
Процессы не продолжают работу при выключенном компьютере.

### Финальный Test

- [ ] Согласованная очередь полностью завершена, настройки заморожены.
- [ ] Рассмотрены отдельно текущий Val и контроль забывания на anchor.
- [ ] Отдельным действием запущена итоговая оценка Test.

```powershell
./start_process.ps1 -Task evaluate -Final
```

Результат: final_test.json, метрики по модели и чанку раздельно.
Качество сравнивать только при одинаковом бюджете, данных и порядке чанков.
Метрики этого режима относятся к последним весам после всей очереди.

## Мониторинг и приемка

Для каждого этапа: monitors/<task>/<chunk или all>/status.json, events.jsonl,
stdout.log, stderr.log; тренировочные этапы имеют monitors/training/<Model>/<chunk>.
Атомарный heartbeat каждые 4 секунды, браузер опрашивает раз в секунду.
Новый запрос не запускается, пока предыдущий цикл обновления не завершен.
В панели процент относится к текущему этапу; CRC и декодирование FLAC/JAMS
показаны раздельно. ETA текущего этапа сглаживается по 30-секундному окну,
выводится в минутах/часах и сбрасывается после сна или смены этапа.
Завершение, ошибка и штатная остановка добавляются в историю из events.jsonl;
история сохраняется после закрытия вкладки и перезапуска сервера. Новые события
показываются уведомлением справа снизу с временем (+05:00) и длительностью.
Для сигнала включить «Звуковые уведомления» в открытой панели; переключатель
разрешает аудио жестом пользователя. Есть кнопка «Проверить звук».
При закрытой вкладке звук не играет; результат остается в истории.
Объем/скорость/ETA, файл, модель/чанк, свободный диск, GPU, loss/epoch/batch,
Val/anchor и время checkpoint доступны без участия агента. Dashboard только читает
статусы и слушает 127.0.0.1; команда stop работает через файл, не через браузер.
Терминальные состояния: completed/error/stopped; PID и устаревший heartbeat
показывают исчезновение или возможную приостановку процесса.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

На временных данных проверять поврежденный ZIP/FLAC, отсутствие JAMS, конфликт
имен и нехватку диска; повторное использование preprocessing; стабильность splits;
восстановление периодических checkpoint и явный переход всех моделей между двумя
искусственными чанками; завершение/ошибку/исчезновение процесса в мониторе.
Реальная проверка первого чанка и GPU-пилот остаются отдельными действиями.

## Дополнительные Фоновые Этапы

После скачивания акустического ZIP с успешным SHA-1:

```powershell
./start_process.ps1 -Task ingest -Chunk luthier_pick_part1
./start_process.ps1 -Task source_catalog -Chunk semihollow_clean_finger
./start_process.ps1 -Task pilot_wait
```

source_catalog читает только официальный каталог ZIP через HTTP Range;
полный архив не скачивает и настройки загрузки не изменяет. Отчет:
`D:/DATA/GuitarTabsTranscription/sources/semihollow_clean_finger/catalog.json`.
До расчета длительностей оба новых кэша оценены консервативным бюджетом
150 ГиБ каждый. При таком бюджете следующая загрузка сейчас не разрешена.

pilot_wait ожидает успешной подготовки Peregrine и распаковки/проверки
Luthier, а также отсутствия активных data workflows. Затем запускает только
пилот четырех моделей на первом подготовленном чанке. Блокировки runner
сохраняются. Ошибка зависимости отменяет запуск; основное обучение не стартует.
Состояние ожидания: `monitors/pilot_wait/all/status.json`.
Остановка ожидания или пилота: команда stop с monitor-dir
`D:/DATA/GuitarTabsTranscription/monitors/pilot_wait/all`.

## Возобновление После Ошибки GPU-Пилота

AdaptiveAvgPool в усеченной модели заменен на эквивалентные floor/ceil
интервалы с mean, без отключения строгой детерминированности CUDA.
Имена модулей, формы и state_dict сохранены. После тестов запущена новая
попытка пилота всех четырех моделей; старые попытки остаются в истории.
Отчеты успешных попыток: `pilot_results/<attempt>.json`, текущий успешный
результат: `pilot_result.json`. Завершенный resume отображается как 100%.

Luthier: 2 797 FLAC целостны, 2 783 трека пригодны, 14 отказов
(7 по ладам, 3 по темпу, 1 по числу струн, 3 конфликта). Найдено 64 группы
точных дубликатов. До подготовки третьего чанка требуется согласовать
канонические aliases с предыдущими чанками; автоматического включения нет.

Сумма кадров пригодных треков: 27 872 622. Полезный объем features+labels
около 27,8 ГиБ; с 5% накладных расходов около 29,2 ГиБ, дополнительно
8 ГиБ временного бюджета. Распаковка уже завершена и повторно не резервируется.
Новый расчет: `sources/semihollow_clean_finger/verified_budget.json`.
Полный бюджет будущих операций около 268 ГиБ плюс резерв 100 ГиБ;
при свободных 379,6 ГиБ остается около 11,6 ГиБ сверх бюджета.
Следующая загрузка и основное обучение в этом этапе не запускаются.

## Итог Исправленного Пилота

Попытка `1791732910767287800` завершила все четыре модели без ошибок,
batch size 256. Полный монитор завершен за 15 мин 56 с. Проверены итоговые
checkpoint: epoch=1, next_batch=0, optimizer state, конечные веса и подпись
текущей конфигурации. Архив отчета: `pilot_results/1791732910767287800.json`.

| Модель | Pilot active F1 | Прогноз 5 эпох первого чанка |
| --- | --- | --- |
| TabCNNBaseline | 0,4401 | 18,89 суток |
| FullFrequencyUNet | 0,5003 | 18,22 суток |
| TruncatedFrequencyUNet | 0,3659 | 17,22 суток |
| AdditiveFrequencyEncoder | 0,4659 | 16,12 суток |

Метрики относятся к ограниченному пилотному Val, не являются итоговой
оценкой качества архитектур. Суммарный прогноз около 70,46 суток только
для первого чанка: грубая линейная экстраполяция с накладными расходами,
не надежный срок. До основного запуска измерить отдельно загрузку батчей,
GPU-шаг и служебные проверки. Частые промахи небольшого LRU при случайных
кадрах могут быть причиной задержек; это гипотеза, а не результат профиля.
Сравнение двух одновременных обучений пока не выполнялось; защитную
эксклюзивную блокировку не обходили. Основное обучение не запускалось.

## Диагностика Загрузчика И Параллельного Обучения

Запуск без основного обучения и загрузок:

```powershell
Set-Location D:\GuitarTabsTranscription
.\start_process.ps1 -Task profile
```

Остановка всей диагностической очереди после текущего шага:

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\profile\all
```

Каждая попытка хранится в `D:\DATA\GuitarTabsTranscription\diagnostics\<attempt>`:
`report.json`, определения дочерних заданий, их отчеты и stdout/stderr.
Мониторы находятся в `monitors\profile\all`; итог успешной попытки также
сохраняется в `profile_result.json`. Обновление панели остается раз в секунду.

- [x] Подтверждено преобладание загрузки/проверок: 120,523 из 132,685 с
  для исходных 64 батчей baseline.
- [x] Добавлены варианты LRU64 с пределом 2 ГиБ и повторное использование
  проверок при неизменных аудио, labels, JAMS и feature-cache.
- [x] Значения API по умолчанию сохранены; первоначальные полные проверки
  и проверки на границах эпох обязательны, изменения файлов отклоняются.
- [x] Завершить сравнение четырех моделей последовательно и двумя парами.
- [x] Проверить новый полный пилот с принятым загрузчиком.
- [x] Зафиксировать выбранные настройки и пересчитанный прогноз.

Принятие загрузчика: минимум 10% ускорения полного прохода, точное
совпадение начальных/итоговых весов и допустимый RAM. Параллельный режим:
минимум 15% уменьшения общего времени, совпадение весов, отсутствие OOM
и не менее 512 МиБ свободной VRAM. Родитель держит эксклюзивную блокировку;
обычное обучение ее обходить не может. При ошибке пары второй процесс
останавливается, оба завершаются до освобождения блокировки.

Попытка `1791734889002143100`: исходные 64 батча 132,685 с, LRU64
28,637 с, LRU64 с validation reuse 24,065 с (ускорение полного прохода
5,51 раза). В измеренном проходе после прогрева все нужные треки
поместились в кэш; объем отображенных тензоров около 220 МиБ.
Рабочий RAM одного процесса 1,20-1,24 ГиБ.

Общее время четырех последовательных процессов 187,195 с, двух пар
105,639 с: сокращение 43,6%. Начальные/итоговые веса и BN buffers
совпали точно; OOM не было; минимально свободно 4596 МиБ VRAM.
Для измеренной работы два процесса рекомендованы. Обычная очередь
пока остается последовательной: ее параллельный запуск требует отдельного
изменения runner с сохранением защиты блокировки и остановки пары.

Полный повторный GPU-пилот `1791735492669149100` завершен для всех четырех
моделей, batch size 256. Веса, BN buffers, optimizer state и история точно
совпали с предыдущим пилотом. Принятый runtime закреплен в
`training_config.json`: `lru_size=64`, `lru_bytes=2147483648`,
`reuse_validation=true`; подпись конфигурации совпадает с новым отчетом.
Значения API по умолчанию не менялись.

| Модель | Пилот, с | Active F1 | Предварительно: 5 эпох Les Paul |
| --- | ---: | ---: | ---: |
| TabCNNBaseline | 93,140 | 0,4401 | 7,115 суток |
| FullFrequencyUNet | 95,937 | 0,5003 | 7,328 суток |
| TruncatedFrequencyUNet | 93,891 | 0,3659 | 7,172 суток |
| AdditiveFrequencyEncoder | 90,594 | 0,4659 | 6,920 суток |

Сумма линейного последовательного прогноза: 28,535 суток первого чанка,
не гарантированный срок. Уменьшение 43,6% из короткого сравнения нельзя
автоматически применять к этому сроку. Для надежного бюджета нужно измерение
основного рабочего набора после отдельно согласованного запуска.
Отчеты: `profile_result.json`, `diagnostics\1791734889002143100\report.json`,
`pilot_results\1791735492669149100.json` под внешним корнем данных.
Основное обучение, Test и новые загрузки в этом этапе не запускались.

Важно: пилот содержит только 16 Train-групп. Его рабочий набор может целиком
поместиться в LRU64, тогда как полный Train содержит 3605 треков. Ускорение
пилота нельзя прямо обещать для полного обучения; новый линейный прогноз
тоже будет предварительным. Прежние 70 суток не являются надежным сроком.

## Последовательная Матрица Ускорений

Команда: `.\start_process.ps1 -Task benchmark`. Очередь автономная,
одновременно работает один диагностический дочерний процесс. Родитель
держит эксклюзивную блокировку; основное обучение не запускается.

- Полный Train первого чанка: seed 42, общий порядок кадров через текущий
  sampler; 4096 кадров прогрева и 16384 измеряемых. Val: 8192 кадров из
  полного Val, независимо от Train. Test не используется.
- По четыре модели последовательно: LRU8, LRU64, текущий validated-cache,
  батчевое чтение, затем отдельная упаковка Train/Val и packed mmap.
- Лучший эквивалентный загрузчик выбирается по сумме времен четырех моделей,
  с порогом 10% относительно текущего и пределом RAM 6 ГиБ на процесс.
- Далее FP32 и AMP FP16 для batch size 256/512/1024. Общий объем кадров
  одинаковый; изменение размера батча/AMP не требует совпадения весов и
  не считается доказательством сохранения качества. Рекомендация требует
  конечных значений, минимум 10% выигрыша и 512 МиБ свободной VRAM.
- Настройки в training_config.json и производственные checkpoint не меняются.
  Исходные кэши сохраняются; дополнительная упаковка требует резерва 100 ГиБ.
  Шарды до 1 ГиБ полезных тензоров, mmap-LRU до 2 ГиБ; SHA-256 и identities
  защищают сборку. Завершенные шарды используются при повторном запуске.
- OOM и несовместимость строгой детерминированности сохраняются как явные
  непригодные варианты; очередь переходит к следующему. Остальные ошибки
  останавливают очередь. Незавершенный замер повторяется с исходных весов.
- Отчеты и restart receipts: `D:\DATA\GuitarTabsTranscription\benchmarks\<id>`;
  итог `benchmark_result.json`. Мониторы: `monitors\benchmark\all`.
  Статусы публикуются и панель обновляется раз в секунду.

Штатная остановка всей очереди:

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\benchmark\all
```

Завершенные задания повторно используются только при совпадении кода,
настроек, данных и digest отчета. Новые прогнозы сохранять после замеров;
не переносить автоматически выигрыш короткого прогона на пять полных эпох.

## Короткий Dev-Пилот

Отдельная команда, не запускающая основное обучение или Test:

```powershell
.\start_process.ps1 -Task dev_pilot -Config D:\DATA\GuitarTabsTranscription\dev\training_config.proposed.json
```

Последовательно: baseline, полный U-Net, усеченный U-Net, additive. Новые веса,
seed 42, Adam 0.001, FP32, batch 256, один проход. При OOM общий batch уменьшается
вдвое и все модели повторяются с нуля; предыдущие попытки сохраняются.
Из полного Train выбираются 32768 кадров (seed 42), из Val 8192 (seed 43).
Индексы, подписи и охват групп сохраняются. Все выбранные packed-примеры
проверяются на точное совпадение с исходниками. Три исключения Dev не меняются.
Упаковка Train/Val сохраняется отдельно в dev/packed с резервом 100 ГиБ.
Каждая модель проходит остановку после первого сохраненного шага, resume
и повторное восстановление завершенного бюджета.

Результаты: `D:\DATA\GuitarTabsTranscription\dev\pilots\<attempt>`.
Итог: `dev\pilot_result.json`; результат Full не перезаписывается.
PNG содержат реальные шаговые loss, Train/Val loss, Val active F1 и одинаковые
звучащие Val-примеры до/после прохода. Карты не доказывают детекторы обертонов,
а короткий пилот не определяет окончательный рейтинг качества.
Остановка: команда stop с monitor-dir `D:\DATA\GuitarTabsTranscription\monitors\dev_pilot\all`.
После пилота основное обучение требует отдельного запуска.

### Результат Dev-Пилота 2026-10-12

Попытка 1791825566421807200 завершена: batch 256 FP32 без OOM.
Выборка охватывает 132 Train-группы и 17 Val-групп. По 128 шагов на модель.
Active F1: baseline 0.3450, Full 0.4128, Truncated 0.3083, Additive 0.4120.
Скорость: соответственно 1072, 966, 1179, 1049 кадров/с.
Все проверки первого шага/resume/завершенного бюджета прошли.
CPU-сравнение исходного и packed-загрузчика дает точное совпадение весов,
BatchNorm, optimizer state и истории для всех четырех архитектур.

Прогноз пяти эпох полного Dev Train (1572472 кадра): 2.04 / 2.26 / 1.85 / 2.08 ч.
Пять отдельных Val-проходов (200261 кадр): 2.98 / 3.58 / 2.65 / 2.95 мин.
Checkpoint за короткий пилот: 0.176 / 0.144 / 0.072 / 0.210 с; это не оценка
всего будущего checkpoint-бюджета. Полное время также включает инициализацию,
проверки и PNG. Общая попытка заняла 258 с. RAM пиково 1.43 ГиБ;
пиковые выделенные PyTorch VRAM не равны полной памяти процесса драйвера.
Прогноз ограничен короткой выборкой и малым резидентным рабочим набором.
Отчет: dev/pilots/1791825566421807200/REPORT.md; индекс PNG: INDEX.md рядом.
Основное обучение и Test не запускались. Следующий запуск согласовать отдельно.

## Основное Обучение Dev

Эксперимент `dev_fp32_seed42_20261012`: новые веса всех четырех моделей,
пять полных эпох, batch 256, FP32, seed 42, Adam 0.001, silence_weight 0.1.
Полный Train 1572472 кадра, Val 200261 кадр. Test и Full не используются.
Допуск проверяет сохраненный Dev-пилот, manifest, подписи выборок, архитектуры
и настройки. Упаковка исходных Train/Val сохраняется, проверяется при запуске
и на границах эпох. Изменение кода/config/данных запрещает resume того же id.

```powershell
.\start_process.ps1 -Task dev_train -Config D:\GuitarTabsTranscription\dev_training_config.json -ExperimentId dev_fp32_seed42_20261012
```

Эта же команда восстанавливает текущую модель без добавления новых эпох.
Завершенные модели проходят проверку checkpoint без повторных optimizer steps.
Результаты: `D:\DATA\GuitarTabsTranscription\dev\experiments\dev_fp32_seed42_20261012`.
Мониторы: `D:\DATA\GuitarTabsTranscription\monitors\dev_train\all`.
Checkpoint: 1000 шагов или 300 секунд, после эпохи и штатной остановки;
best по текущему Val active F1, last для восстановления.

```powershell
.\.venv\Scripts\python.exe experiment_runner.py stop --config dev_training_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_train\all
```

Очередь останавливается при OOM/ошибке, не меняет batch и не пропускает модель.
Монитор обновляется каждую секунду, отдельно показывает остаток эпохи и очереди.
После каждой эпохи сохраняются реальные метрики и PNG всех моделей, карты
одинаковых звучащих Val-примеров, шаговый loss без выдуманных точек.
Прогноз 8–10 часов уточняется по реальному полному проходу. Test требует
отдельного согласованного запуска после завершения и фиксации настроек.

## Диагностика После Dev: Задачи По Обсуждению С Валей

План зафиксирован 14.10.2026. Это постоянный чек-лист следующего этапа;
по завершении каждой задачи отмечать пункт и добавлять путь к отчету.
Запись плана не запускает процессы, загрузки или новое обучение.

### Исходный Результат

- [x] Все четыре модели завершили пять эпох в `dev_fp32_seed42_20261012`.
- [x] CPU-аудит checkpoint и историй выполнен; Test не использовался.
- [x] PDF для Вали подготовлен: `D:\DATA\GuitarTabsTranscription\dev\experiments\dev_fp32_seed42_20261012\post_training\output\pdf\GuitarTabs_Dev_Results_Valya.pdf`.

Лучшие Val active F1: baseline 0.4007, полный U-Net 0.3904,
усеченный U-Net 0.4037, additive 0.3855. У всех лучший результат на первой
эпохе; снижение Train loss и рост Val loss требуют диагностики до продолжения.
Это один seed, не доказанный статистически устойчивый рейтинг архитектур.

### 1. Покадровый Вход И Предсказания

- [x] Проверить путь аудио -> Log-Mel -> GuitarDataset/packed -> forward всех моделей: формы, ось частот, текущий кадр и его target.
- [x] Показать несколько соседних Val-кадров с временем, входом, разметкой и предсказаниями четырех моделей; сохранить одинаковые примеры для сравнения.
- [x] Проверить границы нот и привязку времени: шаг 256/16000 = 16 мс; FFT-окно 2048/16000 = 128 мс. Контекст 1 не означает окно аудио длиной 16 мс.
- [x] Подтвердить эквивалентность исходного и packed-входа на проверяемых примерах.

### 2. Шесть Голов И Объяснение По Струнам

- [x] Проверить уже существующие шесть независимых Linear-голов и порядок струн 6 -> 1; общий энкодер не считать шестью независимыми моделями.
- [x] Добавить анализ влияния Mel-бинов на выбранный лад конкретной струны, например маскированием диапазонов; фиксировать метод, пример, checkpoint и целевой logit.
- [x] Сопоставить объяснения всех четырех моделей на одинаковых звучащих Val-примерах. Общие карты энкодера не выдавать за карты отдельной струны или доказанные детекторы обертонов.

Перестройка архитектуры сейчас не требуется автоматически: сначала проверить
контракт, который уже предусматривает шесть прогнозов. Новую архитектуру,
если она понадобится после диагностики, согласовать отдельно.

### 3. Ошибки На Val

- [x] Посчитать precision, recall и active F1 отдельно для каждой струны для best и last checkpoint.
- [x] Разделить пропуски звучащих нот, ложные ноты в тишине и неверные лады; показать ошибки по ладам и матрицы смешения классов.
- [ ] Сохранить фрагменты предсказанной табулатуры рядом с разметкой, аудио и спектрограммой; не выбирать только удачные примеры.
- [x] Указать фактическое время каждой модели, отдельно обучение, Val и экспорт, по сохраненным runtime.json; не восстанавливать отсутствующие замеры предположениями.

### 4. Проверка Данных И Режима Оценки

- [ ] Проверить аудио/JAMS и временное выравнивание, включая случаи известных ошибок синтеза; причины проблем сохранять без молчаливой правки разметки.
- [x] Сравнить Train/Val по композициям, тембрам, струнам, ладам и тишине; проверить дубли и отсутствие утечки групп.
- [x] Проверить eval-режим, BatchNorm и неизменность статистик/RNG при оценке и экспорте; при необходимости провести отдельный диагностический замер, не менять сохраненные checkpoint.
- [ ] Сформулировать подтвержденные проблемы и гипотезы отдельно. Рост Val loss не считать доказательством единственной причины или необходимости большего числа эпох.

### 5. Проверка Первоисточников

- [ ] Найти оригинальные статьи и код TabCNN и конкретной сравниваемой U-Net; при неоднозначности уточнить, какую работу имел в виду Валя.
- [ ] Проверить заявления про 8 и до 100 эпох, критерий остановки, optimizer, lr, batch, loss, вход и протокол разделения данных; сохранить ссылки и точные условия.
- [x] Отдельно обозначить, что наш TabCNNBaseline - заданный 1D Log-Mel baseline, а не точное воспроизведение оригинального TabCNN. Не переносить чужой бюджет эпох напрямую.

### 6. Контролируемые Эксперименты

- [ ] По диагностике предложить небольшую очередь и согласовать настройки до запуска: learning rate, затем регуляризация/early stopping или другой подтвержденный фактор.
- [ ] Менять один фактор за раз; фиксировать данные, seed, бюджет, модель, optimizer и критерий выбора. Для архитектурного сравнения сохранять сопоставимые условия.
- [ ] Не продолжать автоматически старую очередь до 8-100 эпох. Новые настройки получают отдельный experiment_id, свои checkpoint и полный журнал; предыдущие результаты сохраняются.
- [ ] Оценить время и память, затем при необходимости изучить внешнюю GPU-мощность. Платную аренду и перенос данных согласовать отдельно.

### 7. GuitarSet И GOAT

14.10.2026 по явной просьбе Лизы запущена параллельная загрузка официальных
`annotation.zip` и `audio_mono-mic.zip`, суммарно 696060555 байт. Другие
варианты аудио пока не нужны. Корень: `D:\DATA\GuitarTabsTranscription\guitarset`.
Запуск: `start_process.ps1 -Task guitarset -Config dev_training_config.json`.
Монитор: `monitors/guitarset_download/all`; итог проверять по
`guitarset/download_result.json` (complete, MD5, CRC), не по одному наличию ZIP.
Докачка поддерживается; повторный запуск не заменяет уже существующие архивы.
Распаковку, конвертацию JAMS и протокол GuitarSet согласовать отдельным этапом.

- [x] Проверить официальный GuitarSet: состав, лицензию, разметку, строй/лады и совместимость временной сетки; оценить загрузку и диск до запуска.
- [ ] Согласовать отдельный протокол: перенос без дообучения либо обучение/дообучение с разделением по исполнителям/композициям и защитой от утечки.
- [ ] GOAT оставить отдельной задачей до получения доступа; не подменять недоступный набор другим.
- [ ] Итоговый Dev Test запускать только отдельно после фиксации настроек и согласования; не использовать для выбора гиперпараметров.

### Процессы, Артефакты И Порядок

Текущий диагностический запуск: `valya_20261014` (14.10.2026).
Все 100 тестов прошли. Реальная очередь завершила 11 этапов за 186,43 с:
полный Train/Val packed сравнен точно, JAMS-разметка совпала; восемь best/last
оценок воспроизвели сохраненные метрики. Получены 84 PNG и PDF на 15 страниц
со шрифтом от 11 пт; все страницы отрендерены и визуально проверены.
Распределение тишины: Train 76,47%, Val 81,11%; тембров 24/11. Найдены две
группы точных дублей аннотаций внутри splits, без пересечения Train/Val;
точных дублей аудио между проверяемыми записями нет.
Это не доказывает физическую слышимость каждой ноты: проверка известных
сбоев VST на слух/по отдельным событиям остается дополнительной задачей.
Конкретная работа U-Net до 100 эпох все еще требует внешней ссылки.

Отчет: `D:\DATA\GuitarTabsTranscription\dev\diagnostics\valya_20261014\Diagnostics_Valya.pdf`.
Индекс PNG и источников: `image_index.json` и `INDEX.md` рядом.

```powershell
.\start_process.ps1 -Task dashboard -Config D:\GuitarTabsTranscription\dev_training_config.json
.\start_process.ps1 -Task dev_diagnostics -Config D:\GuitarTabsTranscription\dev_training_config.json -ExperimentId dev_fp32_seed42_20261012 -AttemptId valya_20261014
```

Результат: `D:\DATA\GuitarTabsTranscription\dev\diagnostics\valya_20261014`.
Каждая задача имеет status, events и stdout/stderr. Повтор с тем же AttemptId
сверяет идентичности и переиспользует только завершенные, проверенные результаты.
Остановка: `experiment_runner.py stop --config dev_training_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_diagnostics\all`.
Лиза дополнительно уточнила кандидатов U-Net++ и LinkNet: включить первоисточники
и отличия в отчет, но не заменять уже обученные архитектуры. Полный LinkNet
не равен нашему AdditiveFrequencyEncoder. Ссылка на конкретный опыт U-Net
до 100 эпох сейчас недоступна; это открытый вопрос, не отсутствие исследований.

Первый пакет: пункты 1, 3 и 4, затем проверка голов и объяснения (2),
литература (5), согласованная очередь экспериментов (6) и GuitarSet (7).
Независимые CPU-проверки допускается выполнять параллельно после оценки RAM/диска.

- [ ] Для каждого длительного процесса создать отдельный монитор, status/events/stdout/stderr, секундный heartbeat и штатную остановку.
- [ ] Каждый этап сохраняет JSON, PNG с источниками и понятный отчет; итог для Вали - PDF со шрифтом не меньше 11 пт.
- [ ] Результаты хранить вне Git: `D:\DATA\GuitarTabsTranscription\dev\diagnostics\<attempt>`. Добавлять сюда ссылки, дату, выводы и дальнейшее решение; события фиксировать в PROJECT_LOG.md.

## GuitarSet И Контроль Learning Rate: 2026-10-14

- [x] Монитор `http://127.0.0.1:8765`, отдельные секундные статусы всех очередей.
- [x] Официальные annotation.zip и audio_mono-mic.zip: MD5/CRC, безопасная распаковка, полное декодирование 360 WAV.
- [x] GuitarSet подготовлен отдельно: `D:\DATA\GuitarTabsTranscription\guitarset\prepared_precision_v2`, 357 принятых записей, 3 в карантине, 680553 кадра. Train/Val/Test не назначены; обучение и оценка GuitarSet не запускались.
- [x] С разрешения Лизы учтена погрешность конца ноты не больше половины исходного аудиосэмпла и только при одинаковой границе кадров. Времена и JAMS не изменены, labels не обрезаны; события сохранены в manifest и receipts. Строгая предыдущая подготовка сохранена отдельно.
- [x] Dev: 15 аудиофрагментов, разметка и прогнозы всех четырех моделей, PNG и PDF на 31 странице: `D:\DATA\GuitarTabsTranscription\dev\error_examples\audio_valya_20261014`. Прослушивание через listen.html. Автоматическая проверка не доказывает слышимость каждой ноты.
- [x] 107 тестов полного набора прошли до запуска GPU; после согласования погрешности отдельно прошли проверки границы кадров и восстановления подготовки.
- [x] Запущен новый отдельный эксперимент `dev_lr0003_seed42_20261014-2338`: свежие веса seed 42, Adam lr=0.0003, пять эпох каждой модели, batch 256, FP32, CUDA. Старый эксперимент и Test не изменяются.
- [x] Четыре модели LR=0.0003 завершили пять эпох; автоматический аудит best/last и сравнительный отчет завершены 15 октября в 08:21.
- [x] Все девять страниц LR-PDF и PNG визуально проверены 15 октября вечером.

Запуск/возобновление: `start_process.ps1 -Task dev_lr_trial -Config D:\GuitarTabsTranscription\dev_lr_config.json -ExperimentId dev_lr0003_seed42_20261014-2338`.
Штатная остановка: `.venv\Scripts\python.exe experiment_runner.py stop --config dev_lr_config.json --monitor-dir D:\DATA\GuitarTabsTranscription\monitors\dev_lr_trial\all`.
Следующий отдельный этап: согласовать протокол GuitarSet и спецификации 1D U-Net++/LinkNet. Новое обучение автоматически не добавляется.

## Параллельная Подготовка Следующего Этапа

- [x] Добавлены research_prepare в CLI/launcher и отдельные CPU-задачи для протокола GuitarSet, спецификаций U-Net++/LinkNet и каталога лабораторной.
- [x] Девять целевых CPU-тестов очереди и панели прошли: число параметров, dense topology, идентификаторы, receipts/tamper, аннулирование при изменении исходника, параллельные процессы, остановка и секундный heartbeat. Конкурирующие CUDA-тесты не запускались.
- [x] `research_20261015_v4` завершен за 23,31 с; повтор за 12,50 с проверил и переиспользовал все три задачи. Каждый ребенок: два CPU-потока, Windows hard RAM limit 2 ГиБ, фактически около 0,4 ГиБ, резерв 100 ГиБ.
- [x] Общий PDF: 6 страниц, текст от 11 пт; все страницы и две схемы визуально проверены. Контрольные суммы защищенных исходников, данных и старых checkpoint не изменились.
- [ ] Согласовать протокол GuitarSet и отдельно реализацию двух новых архитектур. Сейчас splits/оценка/обучение GuitarSet и новые модели не запускаются.

CPU-очередь независима от `dev_lr0003_seed42_20261014-2338`, не меняет его исходники/состояния. При ошибке или остановке завершается только подготовительная очередь. Результаты вне Git в `D:\DATA\GuitarTabsTranscription\research\research_20261015_v4`. Завершенные задания проверяются по SHA-256 перед переиспользованием; незавершенные повторяются целиком.

Результаты: GuitarSet 357 записей, 30 композиционных заданий, 6 исполнителей, 178 comp и 179 solo; точных дублей файлов/PCM/note_midi не найдено. Все 30 заданий встречаются у разных исполнителей: будущий performer-disjoint протокол не равен composition-disjoint. Подготовлены два предложения (внешний перенос и шестикратный performer holdout); splits не назначены. Спецификации: U-Net++ 2 054 620 и LinkNet 2 278 204 trainable parameters; классы не реализованы. Каталог содержит 330 артефактов и 15 аудиоклипов. Первый запуск остановился на TLS; установлен truststore 0.10.5 из PyPI для штатного системного trust store, проверка сертификатов не отключалась. Предыдущие попытки и журналы сохранены.

## Следующая Автоматическая Очередь: Регуляризация

**Восстановление 15 октября утром:** Windows перезапустилась для обновления
примерно в 06:37–06:39, процессы пришлось запустить снова. У LR-опыта три модели
завершили 5/5 эпох; Additive восстановлен с checkpoint 4/5 и продолжает пятую
эпоху на CUDA. Завершенные модели не переобучаются. Зависимая регуляризация
вновь ожидает полный LR-отчет под тем же experiment_id; новых весов WD пока нет.
Панель запущена снова. Новые PID: LR 25896, WD 11484. Неподтвержденные шаги после
последнего checkpoint пересчитываются; прежние checkpoint и результаты сохранены.

Лиза поручила выбрать следующий опыт и вернется 15 октября к 19:00. Выбран один
фактор: Adam weight_decay=0.0001 при прежнем lr=0.0003; без перехода на AdamW.
Baseline → Full U-Net → Truncated U-Net → Additive, новые одинаковые seed42 веса,
пять полных эпох, batch256, FP32, context1, silence_weight0.1, прежние Train/Val.

- [x] CPU-проверки всех четырех моделей: пять эпох, точное восстановление после первого шага, optimizer state/BN/history, запрет повторного обучения и изменений WD/начальных весов. Два приемочных теста прошли за 79,523 с, с CUDA_VISIBLE_DEVICES пустым.
- [x] Запущена ожидающая очередь `dev_wd0001_seed42_20261015-night` через dev_regularization_trial и dev_regularization_config.json. PID 2140, статус waiting; queued.json закрепляет настройки/данные/код. Новое обучение пока не началось.
- [x] После успешного завершения dev_lr0003_seed42_20261014-2338 и его отчета регуляризация автоматически стартовала, подписи проверены.
- [x] Четыре модели с WD=0.0001 завершили по пять эпох, аудит best/last и сравнительный отчет закончены 15 октября в 15:27. Все девять страниц PDF и PNG визуально проверены вечером.

Вечерний итог: все три опыта (включая исходный lr=0.001) завершены, всего 12
запусков моделей по 5 эпох. Повторный read-only CPU-аудит проверил 24 checkpoint,
конечность весов/Adam, полные бюджеты last по 30715 шагов, исходные сигнатуры и
метрики из сохраненных confusion matrices. Новый inference/обучение не выполнялись.
Лучший наблюдаемый Val active F1: Truncated U-Net, LR=0.0003 без WD, 0.417057.
При WD его best 0.414665, last 0.399729 против 0.394688 без WD. Один seed;
в 9/12 запусков best получен на первой эпохе, десятки дополнительных эпох не
назначать автоматически. Test и GuitarSet не оценивались. Краткий итог для Вали:
`D:\DATA\GuitarTabsTranscription\reports\dev_controls_20261015\Valya_Dev_Summary.pdf`
(2 страницы, от 11 пт, визуально проверено); audit.json, SUMMARY.md и PNG рядом.
Новых ожидающих обучений нет. Следующий эксперимент/внешняя оценка согласуются отдельно.

Монитор отдельный: `monitors/dev_regularization_trial/all`. Last каждые 1000
шагов/300 с, после эпохи и остановки; best по Val active F1. Результаты отдельные
в `dev/experiments/dev_wd0001_seed42_20261015-night`. Старые данные и результаты
не меняются, Test/GuitarSet не используются. Предварительная оценка 8–10 часов
после нынешней очереди, не гарантия; в 19:00 автоматически не прерывать шаги.
После итогового отчета никаких дополнительных опытов не добавлять.

## Внешняя Оценка GuitarSet: Завершена 15 Октября

- [x] Добавлены CLI/launcher guitarset_evaluate и отдельные секундные мониторы.
- [x] До inference закреплены восемь best-checkpoint по Dev Val и три звучащих примера исполнителей 00/02/04.
- [x] Проверены SHA-256 аудио/JAMS/features/labels, сетка, длины и 357 принятых записей (680553 кадра); три карантинные исключены.
- [x] Последовательно на CUDA FP32 batch256 оценены все восемь вариантов; без optimizer, дообучения и SynthTab Test. Очередь завершилась за 352,944 с.
- [x] Сохранены confusion matrices и loss по трекам, пострунные и групповые метрики, macro-track F1 и 1000 bootstrap-повторов по 30 композиционным группам с общими выборками seed42.
- [x] Проверены resume по трекам, метрики, защита от подмены/смешения вариантов, блокировка, RNG/BN; четыре целевых CPU-теста прошли. Полный набор тестов заново в этом этапе не запускался.
- [x] Сохранены одинаковые примеры, первые три категории ошибок, аудио, PNG, карты активаций и индекс. Четыре страницы PDF (от 11 пт) визуально проверены.

Attempt: `guitarset_external_20261015`, результаты в
`D:\DATA\GuitarTabsTranscription\guitarset\evaluations\guitarset_external_20261015`.
Active F1 без WD / с WD: baseline 0.3163 / 0.3300; Full 0.3053 / 0.3109;
Truncated 0.2637 / 0.2627; Additive 0.3072 / 0.3161.
Лучший наблюдаемый результат baseline WD: 95% композиционный bootstrap CI
[0.2867; 0.3789]. Один train seed; превосходство архитектуры не доказано.
Названия проверены против SynthTab Train/Val: точных нормализованных совпадений
нет, но идентификаторы упражнений GuitarSet не доказывают музыкальную независимость.
После просмотра GuitarSet уже не нетронутый набор для будущего подбора.
Источники и checkpoint не изменены. Очередь закончена, следующих запусков нет:
новые модели, обучение и SynthTab Test требуют отдельного согласования.

## Пилоты U-Net++ И LinkNet

- [x] Добавлены FrequencyUNetPlusPlus (2054620 параметров) и FrequencyLinkNet (2278204) по спецификации research_20261015_v4; прежние четыре модели не изменены.
- [x] Отдельные CLI/launcher dev_architecture_pilot и конфигурация: LR=.0003, WD=0, FP32, один проход; прежние 32768/8192 индексов и закреплённые звучащие Val-примеры.
- [x] Целевые проверки форм/соединений/градиентов, hooks, state_dict, точного CPU-resume и строгого CUDA backward: пять тестов прошли.
- [x] Полный suite через отдельный монитор: 125 тестов прошли за355,631с; затем точное совпадение всех40960 выбранных исходных/packed примеров и реальные пилоты U-Net++ → LinkNet под эксклюзивной GPU-блокировкой.
- [x] Первый сохранённый шаг, resume и завершённый бюджет обеих моделей проверены; batch256, по128 шагов, OOM не было.
- [x] Сохранены фактические loss/F1/скорость/память и предварительный бюджет полного Dev, PNG/активации до и после, PDF от11пт. Все шесть страниц визуально проверены. CPU-аудит сверил checkpoint,128 loss-точек, curves.json и F1; экспорт не меняет RNG, BN, режимы и веса.

Результаты: `dev/architecture_pilots/architectures_20261015`; monitor:
`monitors/dev_architecture_pilot/all`, обновление1с. Штатная остановка через stop
с этим monitor-dir; повтор того же attempt продолжает только совместимые состояния.
После отчёта остановиться. Основное обучение, GuitarSet и SynthTab Test не запускать;
пилотные веса не переносить. Предыдущий Dev-пилот имел LR=.001, прямой рейтинг
коротких F1 между старыми и новыми пилотами некорректен.

Итог пилота: U-Net++ Train loss1.9840, Val loss2.4928, active F1=.435026,
822.7 кадров/с, RAM1.35ГиБ, Torch VRAM633МиБ; LinkNet Train loss2.3847,
Val loss2.4822, F1=.412417, 851.0 кадров/с, RAM1.45ГиБ, VRAM452МиБ.
Скорость без checkpoint; в пилоте checkpoint сохранялся каждый шаг для проверки
восстановления (12.27/10.95с отдельно). Прогноз пяти полных Dev-эпох:
U-Net++ Train2.65ч + Val0.08ч; LinkNet Train2.57ч + Val0.05ч. Инициализация,
checkpoint и экспорт дополнительно; малый рабочий набор, срок не гарантирован.
Вся очередь с тестами и сверкой завершилась за589.742с. Основное обучение не
стартовало, ожидающих задач нет. Источники: report.json, audit.json, identity.json,
artifact_index.json и REPORT.pdf в каталоге попытки. Пилотный F1 не является
оценкой на полном Val или доказательством превосходства над старыми моделями.

## Полное Обучение U-Net++ И LinkNet

Одобрен первый опыт, без дополнительных seed. Отдельный runner/launcher
`dev_architecture_train`, конфигурация `dev_architecture_training_config.json`.
Experiment ID: `dev_architectures_lr0003_seed42_20261015`.

- [x] Реализованы отдельная очередь, допуск по pilot identity/checkpoint/audit, фиксация свежих initial_weights.pt и неизменность старых модулей.
- [x] Целевые CPU-проверки пяти эпох/resume двух моделей и формирования шестимодельного PDF прошли; дополнительные проверки порядка очереди, остановки и изменения identity добавлены.
- [x] Полный suite:130 тестов за354.672с, повторный допуск по `architectures_20261015` и проверка Dev/packed успешны. Начальные веса U-Net++ закреплены, step0 checkpoint создан.
- [ ] В работе с15октября20:57:50: U-Net++ → LinkNet, новые seed42 веса, по5 эпох, Adam LR=.0003 WD0, batch256 FP32, Train1572472/Val200261, context1, silence_weight.1; без AMP/scheduler/early stopping.
- [ ] CPU-аудит best/last,30715 шагов last, optimizer, histories/curves и неизменности прежних результатов; затем пострунные best/last на полном Dev Val.
- [ ] Два best, выбранные по Dev Val, на357 GuitarSet-записях; те же фиксированные примеры и bootstrap, resume по трекам. Старую8-вариантную оценку не изменять.
- [ ] Сводка6 архитектур при LR=.0003 WD0 и5 эпохах; WD=.0001 отдельно. JSON/PNG/audio/индекс/PDF от11пт, визуальная проверка всех страниц после завершения.

Монитор `monitors/dev_architecture_train/all`, статус1с, эксклюзивная GPU-блокировка,
RAM до6ГиБ/процесс, резерв100ГиБ. Last каждые1000 шагов/300с, после эпохи/остановки;
best по полному Dev Val active F1. Повтор experiment_id продолжает общий бюджет;
ошибка/OOM останавливает очередь, batch автоматически не меняется. Windows execution
request удерживает систему от автоматического сна только пока работает очередь,
не меняя power plan. Прогноз двух моделей около5.4ч плюс checkpoint/экспорт и
диагностика, уточнить после первой полной эпохи. После отчёта остановиться:
новые seed, Full, дообучение GuitarSet и SynthTab Test не запускать.

Запуск подтверждён: реальный PID2804, U-Net++ epoch1, первые батчи выполняются
на CUDA, RAM около1.3ГиБ, Torch VRAM633МиБ. Подготовительная первая попытка была
штатно остановлена до обучения для усиления фиксации новых checkpoint и manifest
GuitarSet; финальный полный suite прошёл после этих изменений. Новые файлы/код
закреплены в experiment.json, исходные веса - initial_weights.pt/initialization.json.
Для контроля завершения добавлена thread-автоматизация u-net-linknet: каждые15мин
проверяет состояние без повторяющихся сообщений, при завершении проверяет все
страницы PDF, дополняет этот чек-лист/журнал и приостанавливается. Для этой проверки
Codex должен оставаться запущенным; сама локальная GPU-очередь от чата не зависит.

Первый плановый checkpoint U-Net++ на шаге1000 проверен read-only на CPU:
epoch0/next_batch1000,256000 кадров, Adam state step1000, сигнатуры совпадают,
веса головы изменились относительно initial_weights.pt. Аудит не делал inference
или optimizer steps; источник first_checkpoint_check.json. Обучение продолжается.

## Автономное Продолжение: Новое Разрешение Лизы

15 октября в21:50 Лиза разрешила после завершения и анализа текущего опыта
самостоятельно выбирать, проверять и запускать следующие обоснованные эксперименты
до завершённого сравнения и итогового отчёта. Это заменяет прежнее указание
остановиться после текущего отчёта и отдельно согласовывать каждый новый seed.
Текущую работающую очередь и закреплённые файлы не менять.

Автоматизация `u-net-linknet` переименована в «Люма: эксперименты GuitarTabs до
итогового отчёта»; проверки каждые30мин, без повторяющихся сообщений. После
проверки результатов и всех страниц PDF фиксировать гипотезу/бюджет/критерии
следующего опыта до запуска, затем тестировать runner и запускать через монитор.
Приоритет после нынешнего сравнения - устойчивость выводов на seed43/44;
многосидовый рейтинг требует одинакового набора seed для сравниваемых моделей.
Не продлевать эпохи и не перебирать параметры без конкретной гипотезы по Dev Val.
Один фактор за раз; при отсутствии новой исследовательской пользы завершить отчёт.

Сохраняются эксклюзивная CUDA-блокировка, строгая детерминированность, resume,
RAM6ГиБ/процесс, резерв100ГиБ, отдельные experiment_id и секундные мониторы.
GuitarSet - уже исследованная внешняя диагностика, не критерий подбора.
SynthTab Test открывать только однократно после фиксации окончательного протокола,
без последующей подгонки. Full/большие загрузки - только при доказанной необходимости
и расчёте бюджета. Платные ресурсы, публикация, push и удаление требуют отдельного
указания. При неясной/повторяющейся ошибке или необходимости решения Лизы сообщить
и приостановить автоматизацию; безопасные подтверждённые ошибки разрешено исправлять
с тестами, не обходя защиту. После достижения цели и итогового отчёта приостановиться.
Работа требует включённого компьютера; проверки агента - работающего Codex.

## Обновление Ресурсов Агента: 16 Октября

Лиза сообщила о восстановлении пятичасового лимита. Режим экономии последних17%
отменён; heartbeat остаётся каждые30мин. Выполнять полноценный необходимый анализ,
реализацию, тесты и визуальную проверку, не откладывать полезную работу только
ради краткости пробуждения. Независимая CPU-подготовка следующего этапа допустима
параллельно текущей CUDA-очереди, если не меняет её закреплённые файлы, не конкурирует
за GPU, соблюдает ресурсные ограничения и ведётся через монитор. Все прежние
научные/технические защиты сохраняются. Лимит не считать постоянно полным;
его исчерпание не является причиной остановки здорового автономного обучения.

## Проверка Seed 43/44: Зарегистрированный Опыт

16.10.2026 01:50 Asia/Yekaterinburg. Предыдущий опыт завершён: обе новые модели
по пять эпох/30715 шагов, CPU-аудит и Dev/GuitarSet готовы. Все шесть страниц PDF
визуально проверены, текст от11пт. Best Dev F1: U-Net++0.3930, LinkNet0.3945;
лучший из шести при seed42 - Truncated0.4171. У пяти моделей best на первой эпохе,
Train loss снижается, Val loss растёт: продление бюджета сейчас не обосновано.

Гипотеза: преимущество Truncated на Dev может зависеть от инициализации и sampler.
Проверяем все шесть архитектур на одинаковых seed43/44, сначала весь seed43,
затем seed44. По пять полных эпох, новые веса, Adam LR=.0003 WD0, batch256 FP32,
context1, silence_weight=.1, прежние Train1572472/Val200261 и packed-кэш.
Остальные условия неизменны; Test и GuitarSet не используются для выбора.
После завершения объединить seed42/43/44: показать каждое значение, среднее,
разброс и согласованность ранжирования. Три seed не считать исчерпывающим доказательством.
Критерий полезности: различить устойчивое преимущество от перестановки рангов;
отсутствие подтверждения также является результатом, не поводом бесконечного поиска.
Остановка: ошибка/OOM/подмена данных/недостаток места/явная остановка; batch не менять.
Следующий опыт автоматически не добавлять до анализа полного matched-набора.
Прогноз12 запусков примерно23–26ч по прежним измерениям, не гарантированный срок.

- [x] Аудит и визуальная проверка предыдущего отчёта.
- [x] Новый изолированный runner, точное CPU-resume для seed43/44, полный suite:132 теста,334.484с.
- [x] Реальный старт CUDA seed43 baseline; checkpoint step1000/next_batch1000 CPU-прочитан, Adam state и конечность проверены.
- [x] Все12 запусков завершены18.10.2026 19:41; last каждой модели30715 шагов/5эпох.
- [x] CPU-аудит36 best/last checkpoint всех18 опытов, Adam/RNG/BN-веса,
  подписи данных, исходный/packed-кэш, истории/графики и хеши проверены.
- [x] Итоговое сравнение seed42/43/44: JSON/Markdown/PNG/PDF5страниц,
  все страницы визуально просмотрены, текст от11пт.

Итог18 октября19:54: Truncated mean best Dev F1=0.4078, SD=0.0141;
baseline0.3968/0.0052; Additive0.3938/0.0068; LinkNet0.3926/0.0038;
U-Net++0.3918/0.0023; Full0.3902/0.0112. SD выборочное по3seed, не95%CI.
Truncated ранги1/5/1, baseline6/1/3: статистическое превосходство не доказано.
Last ниже best у18/18, best эпоха1 у9/18. Продление эпох/новые LR-опыты не обоснованы.
Результаты: D:\DATA\GuitarTabsTranscription\reports\matched_seeds_20261018.
Очередь завершена, новых обучений не запускать. Автоматизация приостановлена после
отчёта. SynthTab Test НЕ использован: это оставшийся отдельный этап после фиксации
окончательного протокола. GuitarSet43/44 и повторная пострунная оценка этих seed
не выполнялись; прежняя внешняя/пострунная диагностика seed42 сохранена.

История: 18.10.2026 12:56 +05:00 по явной просьбе Лизы очередь ВОЗОБНОВЛЕНА,
Python PID21272, монитор8765 запущен, автоматизация u-net-linknet ACTIVE.
Девять завершённых запусков восстановлены без обучения; Additive seed44 продолжен
со step8358. Новый checkpoint step9358/epoch1/next_batch3215 CPU-прочитан,
seed44 и Adam state подтверждены. Код/данные/config не менялись, резерв274.6ГиБ.
Ниже сохранена историческая точка паузы; запрет возобновления снят просьбой18 октября.

Очередь `dev_seeds43_44_20261016` штатно остановлена Лизой 16.10.2026 19:17 +05:00
для игры. PID28888 завершился, автоматизация u-net-linknet PAUSED. Не возобновлять
без явной просьбы Лизы. Готовы9/12 моделей. Точка продолжения: seed44,
AdditiveFrequencyEncoder, завершена1 эпоха; текущая эпоха2, next_batch2215
(нулевой индекс следующего батча), global_step8358. Last checkpoint CPU-прочитан,
Adam state присутствует, веса конечны. Далее после Additive остаются U-Net++ и LinkNet.
Возобновлять прежний experiment_id через start_process.ps1 -Task dev_seed_replicates
-Config D:\GuitarTabsTranscription\dev_architecture_training_config.json
-ExperimentId dev_seeds43_44_20261016; новый опыт не создавать и завершённые не переобучать.

Монитор остановленной очереди:
монитор `D:\DATA\GuitarTabsTranscription\monitors\dev_seed_replicates\all\status.json`.
Артефакты в `dev/experiments/dev_seeds43_44_20261016`, подписи закреплены в experiment.json.
Прежние pinned-модули и результаты не изменены; новый runner/тесты/ветка launcher отдельно.
Heartbeat u-net-linknet обновлён на новую очередь, интервал30мин сохранён.

## Ограничения SynthTab (Лицензия)

Лицензия CC BY-NC 4.0: использовать с атрибуцией и без коммерческого применения
с учетом условий лицензии. README сообщает ошибки VST при последовательных
нотах одинаковой высоты на одной струне без паузы: следующая нота иногда не звучит.
Порядка 3,5–3,6% времени соответствующих синтезов проблемны по оценке авторов.
Целостный ZIP и корректная JAMS не гарантируют правильный исходный синтез.
В исследовательском отчете отдельно указать это ограничение и цитирование SynthTab.
Данные, URL-токены, логи, кэш и checkpoint в Git не публиковать.
