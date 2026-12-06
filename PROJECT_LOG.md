# Журнал проекта

- 2026-10-25T11:18:00+05:00: По просьбе Лизы/Вали сделаны5схем фактической GOAT-архитектуры:общий frozen backbone/две головы,pointwise без temporal mixing,bidirectional Mamba2блока наветвь,residual/Mamba-1 внутренности,окно33/crop17/маски. Новый CPU-only reporting/goat_architecture.py сверяет AST TemporalHead и SHA закреплённого core.py,читает установленный официальный mamba_simple.py без CUDA/inference/обучения. Выходы внеGit D:\DATA\GuitarTabsTranscription\reports\goat_architecture_20261025:REPORT.pdf(5страниц),REPORT.md,PNG/SVG,architecture_contract.json,sources.json. Добавлен единый reporting/common.py(JSON→PDF+Markdown),research_template.json,REPORTING_STANDARD.md и reporting/check_pdf.py;фиксированный порядок8исследовательских разделов,единый стиль/таблицы/шрифты>=11пт,источники обязательны,visualQA не выставляется автоматически. Старые отчёты не переписывались,training source/registration/checkpoints/Test/budget не менялись.7тестов reporting и61GOAT CPU unittest успешны. PDF отрендерен PopplerPNG,все5страниц визуально просмотрены после исправления наложения подписи/стрелки Mamba-блока;минимальныйPDFтекст11пт,кириллица проверена. Для новых отчётов использовать REPORTING_STANDARD.md и общий renderer вместо отдельных ad hoc PDF-функций.

- 2026-10-25T06:17:00+05:00: GOAT конечная очередь полностью завершена. Последний pointwise44 best Val.1650318911,elapsed6759.8461с. Все22last/best CPU-аудированы:SHA/finite model+optimizer/request identity/manifest,3базы5эпох17300шагов,19голов10эпох32620шагов,history/cursor0,best=maxVal,no-decay optimizer group. final_registry SHA35396fa31d0c6fae5ed55b740d8fa88bc185241cbb48da14c1f93c70c38a8f21 закреплён доTest marker;15comparisons/270immutable receipts подтверждены. Исходные маски288версий,unknown255/known0..25,разделение36/9/3групп без пересечений,counts/metrics и paired bootstrap1000seed42 по3группам пересчитаны и совпали. Итоговый Test Mamba42/43/44=.2180349302/.0900522766/.2007581054 против pointwise=.2965924792/.3365676986/.3489222424; средние.169615/.327361. Выбранная Mamba не показала пользы; ограничение30.1210%меток,3группыplayer1 и active targets лишь наструнах1-2 явно отражены. Ledger inactive175254.57938370027с=48.681828/72ч,parent23048 завершён,eval stderr пустой. Созданы внеGit final_report_v1/audit.json,report_data.json,sources.json(947источников),primary_pairs.json,Markdown/PDF,figures/,pages/. Все15страниц PDF отрендерены PopplerPNG и визуально просмотрены, исправлено отображение N/A по струнам; min11pt,клиппинга/наложений нет. pdf_checks.json и report_complete.json закрепляют SHA PDF18746062fc1ce896645df0ae7bef44e6c77f79dce198719a4d3bf7361bcbb542. Исходные compute/Test receipts не переписывались; финальный QA отдельный marker. Никаких новых опытов,повторного Test,тюнинга,push/публикации. Наблюдение goat-mamba завершено после отчёта; u-net-linknet не менялось.

- 2026-10-25T04:12:00+05:00: GOAT Mamba Truncated T33 LR.0001 WD.0001 seed44 завершена10эпох/32620шагов/history10/cursor0/60Adam state. CPU-аудит last/best SHA,finite weights обоих checkpoint,best=maxVal,report complete/test_evaluated=False успешен. Best masked Val.1688826066(epoch2),elapsed8246.2648с; вариативность головы на общем frozen backbone, не Test/не независимый encoder fit. Готовы18/19голов. Последний pointwise seed44 уже epoch2/step4961; далее только закрепление22fits/final_registry ДО зарегистрированного Test. Parent23048 жив/heartbeat свежий/error=null,новый resume stderr и текущий worker stderr пустые. Бюджет46.9341/72GPUч,Test закрыт; настройки не меняются, дополнительных опытов нет.

- 2026-10-25T01:42:00+05:00: GOAT pointwise Truncated seed43 завершён10эпох/32620шагов/history10/cursor0/16Adam state. CPU-аудит last/best SHA,finite weights обоих checkpoint,best=maxVal,report complete/test_evaluated=False успешен. Best masked Val.1645845367(epoch10),Mamba43.1555499170; на этом seed контроль выше, вывод только по Val на общем frozen backbone, не Test/не независимые encoder fits. Elapsed7154.1983с. Готовы17/19голов. Mamba seed44 уже epoch1/step3049,после неё только pointwise44. Parent23048 жив/heartbeat свежий/error=null,новый resume stderr пустой,worker лишь известный cuBLAS warning. Бюджет44.4347/72GPUч,Test закрыт; настройки не меняются, дополнительных опытов нет.

- 2026-10-24T23:42:00+05:00: GOAT финальная Mamba Truncated T33 LR.0001 WD.0001 seed43 завершена10эпох/32620шагов/history10/cursor0/60Adam state. CPU-аудит last/best SHA,finite weights обоих checkpoint,best=maxVal,report complete/test_evaluated=False успешен. Best masked Val.1555499170(epoch2),seed42.1817145716; заметная вариативность головы на том же frozen backbone, не независимый encoder fit/не Test. Elapsed8305.8253с. Готовы16/19голов. Pointwise seed43 уже epoch2/step4398; далее Mamba44/pointwise44 по закреплённому плану. Parent23048 жив/heartbeat свежий/error=null,новый resume stderr и текущий worker stderr пустые. Бюджет42.4347/72GPUч,Test закрыт; настройки не меняются, дополнительных опытов нет.

- 2026-10-24T21:12:00+05:00: GOAT вся LR/WD-сетка завершена: последняя T33 LR.001 WD.0001 seed42 best masked Val.1557349790(epoch8),10эпох/32620шагов/history10/cursor0/60Adam state. CPU-аудит last/best SHA,finite weights обоих checkpoint,best=maxVal,report complete/test_evaluated=False успешен. Elapsed2894.0848с только последний resume; полная стоимость в ledger/accounting. Все6комбинаций T33 (default reused) повторно сверены с select_best tolerance.002: final_selection победитель LR.0001 WD.0001,Val.1817145716,при равенстве с WD0 меньшая зарегистрированная стоимость8589.1454с против8779.7555с. Готовы15/19голов. Уже обучается Mamba seed43 на том же frozen Truncated backbone, далее pointwise43/Mamba44/pointwise44; это head variation, не независимые повторы encoder. Parent23048 жив/heartbeat свежий/error=null,новый resume stderr пустой,worker лишь известный cuBLAS warning. Бюджет39.93/72GPUч,Test и final_registry ещё не открыты; pinned-код/data/config не менялись, здоровая очередь без вмешательства.

- 2026-10-24T20:10:00+05:00: Лиза явно попросила продолжить после завершения игры. До старта прежние parent/relay отсутствуют, Enshrouded не запущен,GPU880МиБ/10%,ledger inactive140031.31045740016с. 61CPU unittest успешен (pytest в venv не установлен, использован штатный unittest discover). Флаг stop.request текущего worker сохранён переносом в stop.user_pause_20261024_200910.request; исходные pinned-модули не менялись. Запущен supervision_resume --resume скрыто с новыми resume_20261024_200910.stdout/stderr.log; original registration/extension/все checkpoint/request/manifest прошли встроенный аудит. Parent23048,relay29412; подтверждён новый step21699/epoch7,error=null,скорость63.24блока/с после проверки кэша. Новый stderr пустой; прежний worker InterruptedError относится к согласованной остановке, не текущей ошибке. Ledger38.9217/72ч active, без сброса/добавления паузы. 14готовых голов переиспользованы, Test закрыт, goat-mamba возобновлён каждые30мин с уведомлением только о существенных изменениях. Пауза17:54 снята новой просьбой пользователя.

- 2026-10-24T17:54:00+05:00: Лиза явно попросила прервать обучение до более позднего продолжения. Отправлен supervision_resume --stop; parent передал stop.request текущему worker, goat-mamba переведён в PAUSED с сохранением настроек. Из-за медленного GPU-батча остановка задержалась; Лиза разрешила принудительно завершить только worker. До отправки сигнала проверено: worker уже штатно вышел, parent status=stopped ('Stopped; committed GOAT receipts retained'), процессы24272/32500 и /proc/3176 отсутствуют; принудительный сигнал НЕ отправлялся. Последний checkpoint T33 LR.001 WD.0001 step21596/epoch6/next_batch2024/history6/60Adam state,request identity и finite weights CPU-проверены; SHA256 d182aa9e708f60116d7066b73e9c4f29ac8538bd29f284c759eb777009adf7b0. Ledger inactive140031.31045740016с=38.897586/72ч, без сброса. Следующее обучение не запускалось,14/19голов готовы, Test закрыт. Resume только после новой явной просьбы Лизы через зарегистрированный supervision_resume --resume с проверкой identity. Код/data/config не менялись.

Уточнение24.10.2026 17:42 +05:00: при повторном чтении worker записал свежий
step21594/checkpoint heartbeat1792845713.9225. Прогресс есть, но один шаг занял
около454с вместо обычных долей секунды. Подтверждена сильная задержка, не полный
останов worker; автоматический перезапуск не выполнялся.

- 2026-10-24T17:42:00+05:00: GOAT operational observation: текущая LR.001 WD.0001 остаётся на step21593/epoch7, worker progress heartbeat не менялся примерно8мин после Checkpoint committed (17:34:20). Parent24272 жив и обновляет свой heartbeat, error=null; resume stderr пустой, worker.stderr только прежний cuBLAS warning. WSLworker3176 жив/Rsl+, CPU time растёт. GPU99%, общая VRAM5603МиБ; nvidia-smi показывает одновременно Enshrouded30360. Возможна конкуренция за GPU, причина задержки не подтверждена; это не объявлено успешным прогрессом или доказанной ошибкой. Код/настройки/бюджет не менялись, перезапусков и закрытия пользовательских приложений нет. Последний ledger139194.4493с=38.6651/72ч active; наблюдение продолжается.

- 2026-10-24T16:10:00+05:00: GOAT grid Truncated Mamba T33 LR.001 WD0 seed42 завершена:10эпох/step32620/cursor0/history10,60Adam state. CPU-проверены report complete/test_evaluated=False,last/best SHA,finite weights обоих checkpoint,best=maxVal. Best masked Val.1716037563(epoch8),elapsed8602.2983с. Готовы14/19голов; это промежуточный Val одного head seed, не финальный выбор/Test. Последняя новая grid-комбинация LR.001 WD.0001 epoch2/step6111,parent24272 жив/heartbeat свежий/error=null; resume_20261023.stderr пустой,worker лишь известный cuBLAS warning. Бюджет37.1673/72GPUч,диск224.4ГиБ. Default переиспользуется, Test закрыт; pinned-код/data/config не менялись, здоровая очередь без вмешательства.

- 2026-10-24T13:40:00+05:00: GOAT grid Truncated Mamba T33 LR.0003 WD.0001 seed42 завершена:10эпох/step32620/cursor0/history10,60Adam state. CPU-проверены report complete/test_evaluated=False,last/best SHA,finite weights обоих checkpoint,best=maxVal. Best masked Val.1809426123(epoch8),elapsed8623.7987с. Готовы13/19голов; это промежуточный Val одного head seed, не финальный выбор/Test. Следующая зарегистрированная комбинация LR.001 WD0 epoch2/step5601,parent24272 жив/heartbeat свежий/error=null; resume_20261023.stderr пустой,worker лишь известный cuBLAS warning. Бюджет34.6692/72GPUч,диск224.4ГиБ. Default переиспользуется, Test закрыт; pinned-код/data/config не менялись, здоровая очередь без вмешательства.

- 2026-10-24T11:10:00+05:00: GOAT grid Truncated Mamba T33 LR.0001 WD.0001 seed42 завершена:10эпох/step32620/cursor0/history10,60Adam state. CPU-проверены report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal. Best masked Val.1817145716(epoch8), совпадает с LR.0001 WD0; не финальный выбор/Test и только один head seed. Elapsed8589.1454с. Готовы12/19голов. Следующая зарегистрированная комбинация LR.0003 WD.0001 epoch2/step5062,parent24272 жив/heartbeat свежий/error=null; resume_20261023.stderr пустой,worker лишь известный cuBLAS warning. Бюджет32.1680/72GPUч,диск224.4ГиБ. Default переиспользуется, Test закрыт; pinned-код/data/config не менялись, здоровая очередь без вмешательства.

- 2026-10-24T08:40:00+05:00: GOAT первая новая grid-комбинация Truncated Mamba T33 LR.0001 WD0 seed42 завершена:10эпох/step32620/cursor0/history10,60Adam state. CPU-проверены report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal. Best masked Val.1817145716(epoch8),default.1781839501,delta+.0035306215; это промежуточный Val одного seed, не финальный выбор/Test. Elapsed8779.7555с. Готовы11/19голов. Следующая зарегистрированная комбинация LR.0001 WD.0001 уже epoch2/step4266,parent24272 жив/heartbeat свежий/error=null; resume_20261023.stderr пустой,worker лишь известный cuBLAS warning. Бюджет29.6663/72GPUч,RAM2.19ГиБ,mmap1.92ГиБ,диск224.4ГиБ. Default переиспользуется, Test закрыт; pinned-код/data/config и здоровая очередь без вмешательства.

- 2026-10-24T06:11:00+05:00: GOAT T1-контроль завершён:10эпох/step32620/cursor0/history10,60Adam state; report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal CPU-проверены. Best masked Val.1650030235(epoch4),T33.1781839501,delta+.0131809266; предварительно согласуется с пользой контекста, но один head seed/Val, не Test-доказательство. Elapsed7859.9776с. Готовы10/19голов. Началась разрешённая LR/WD-сетка, T33 LR.0001 WD0 epoch2/step3517,parent24272 жив/heartbeat свежий/error=null;новыйlauncher stderr пустой,worker лишь известный cuBLAS warning. Ledger97783.3271с=27.1620/72ч,RAM2.21ГиБ,mmap1.957ГиБ,VRAM705МиБ,диск224.4ГиБ. Default LR.0003 WD0 не повторять; Test закрыт,pinned-код/data/config не менялись, здоровая очередь без вмешательства.

- 2026-10-24T04:11:00+05:00: GOAT T257 завершено:10эпох/step32620/cursor0/history10,60Adam state; report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal CPU-проверены. Best masked Val.1512201176(epoch1),elapsed23171.1562с. Window selection закрепилT33, что соответствует всем4Val:33=.1781839501,65=.1691851219,129=.1647618407,257=.1512201176; это не Test и один head seed. Готовы9/19голов. T1-контроль обучается epoch3/step6907,parent24272 жив/свежийheartbeat/error=null. Новыеlauncher stderr пустые,worker лишь известный cuBLAS warning. Ledger90584.0098с=25.1622/72ч,RAM2.19ГиБ,mmap1.890ГиБ,VRAM684МиБ,диск224.4ГиБ. ПослеT1 только зарегистрированная LR/WD-сетка с переиспользованием default; Test закрыт,pinned-код/данные/config не менялись.

- 2026-10-23T21:40:00+05:00: GOAT T129 завершено после совместимого resume:10эпох/step32620/cursor0/history10,60Adam state, report complete/test_evaluated=False. CPU-аудит last/best SHA,finite weights,best=maxVal успешен. Best masked Val.1647618407(epoch4),нижеT33.1781839501 иT65.1691851219; не Test и не финальный выбор. Report elapsed2265.7581с относится только к последнему resume, для полной стоимости сохранять прежние charged seconds из gpu_task_accounting/ledger. НачатоT257,epoch1/step2798,parent24272 жив/свежийheartbeat/error=null;новыйlauncher stderr пустой,worker лишь известный cuBLAS warning. Ledger67149.4685с=18.6526/72ч,RAM1.40ГиБ,mmap.917ГиБ,VRAM860МиБ,диск224.5ГиБ. Готовы8/19голов, Test закрыт, никаких изменений pinned-кода/данных/config или повторовготового.

- 2026-10-23T20:43:00+05:00: Лиза сообщила о выключении ПК и явно попросила панель/продолжение. Проверен последний parent: старый worker прекратился около23октября00:37 без Python traceback в worker.stderr (только известный cuBLAS warning). Процессов обучения/WSL до старта не было, ledger уже inactive,63667.8636888с=17.685518/72ч; время выключения не добавляли, бюджет не сбрасывали. T129 last step28000/epoch8/next_batch1904/history8/60Adam state безопасно CPU-прочитан, веса конечны;7готовых голов сохранены. 61тест снова успешен. Панель dashboard_gpu поднята скрыто,HTTP200,открытиеURL отправлено в Codex. Та же supervision_resume --resume стартовала20:41:24, original SHA/registration/checkpoint/request/manifest прошли аудит; новый parent24272, WSLworker359. После проверки кэша подтверждён свежий шаг28014 девятой эпохи,error=null,stderr новогоlauncher пустой. Никаких повторов готовых моделей/правок pinned-кода/данных/config, Test закрыт. Наблюдение goat-mamba ACTIVE, u-net-linknet не менялось.

- 2026-10-22T21:53:00+05:00: GOAT окно33 Truncated Mamba seed42 завершено:10эпох/step32620/cursor0/history10,60Adam state; report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal CPU-проверены. Best masked Val.1781839501(epoch8),T65.1691851219,delta+.0089988282; это промежуточный Val одного seed, не окончательный выбор окна/Test. Elapsed9238.7740с. НачатоT129,epoch2/step3915,parent24492 жив/свежийheartbeat/error=null. Launcher stderr пустой;worker только известный cuBLAS warning. Ledger53774.8952с=14.9375/72ч,RAM2.32ГиБ,mmap1.966ГиБ,VRAM863МиБ,диск224.5ГиБ. Завершены7/19голов; далее129/257, никаких повторовT65/новыхнастроек. Здоровая очередь оставлена без вмешательства.

- 2026-10-22T19:23:00+05:00: GOAT первичные3пары/6голов T65 завершены. Truncated Mamba10эпох/step32620/cursor0/history10,60Adam state; last/best SHA,finite weights,best=maxVal,report complete/test_evaluated=False CPU-проверены. Best masked Val.1691851219(epoch8),его контроль.1596122918,delta+.0095728301,elapsed11089.7514с. Это Val одного seed, не Test/независимый encoder repeat. hybrid_selection.json выбрал Truncated из3гибридов поVal, что соответствует их scores (.1691851/.1154906/.1128973). Начато разрешённое окно33,epoch2/step5473,parent24492 жив/свежийheartbeat/error=null. Launcher stderr пустой,worker только известный cuBLAS warning. Ledger44776.2424с=12.4378/72ч,RAM2.22ГиБ,mmap1.966ГиБ,VRAM705МиБ,диск224.5ГиБ. Test закрыт; T65 не повторять, далее33/129/257/T1 и сетка по плану, pinned-код не менять.

- 2026-10-22T16:23:00+05:00: GOAT Truncated pointwise T65 seed42 завершён:10эпох/step32620/cursor0/history10,16Adam state; best masked Val.1596122918(epoch4),elapsed7579.5662с. CPU-проверены report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal. Все3pointwise готовы, всего5/19голов. Truncated Mamba T65 epoch2/step3673; parent24492 жив/heartbeat свежий/error=null, launcher stderr пустой; worker содержит только известный cuBLAS primary-context UserWarning. Ledger33972.6378с=9.4368/72ч,RAM2.25ГиБ,mmap1.913ГиБ,VRAM757МиБ,диск224.5ГиБ. После текущего10эпохного запуска runner выберет лучший из3гибридов по Val, пока выбора нет. Test закрыт, здоровая очередь не менялась/не перезапускалась.

- 2026-10-22T14:23:00+05:00: GOAT Full Mamba T65 завершена:10эпох/step32620/cursor0/history10,60Adam state; CPU-аудит report complete/test_evaluated=False,last/best SHA,finite weights,best=maxVal успешен. Best masked Val.1128973072(epoch10),Full control.1096410754,delta+.0032562319; предварительный небольшой Val-прирост одного seed, не Test/обобщённое доказательство. Elapsed3877.3797с. Завершены4/19голов. Truncated pointwise epoch2/step5446,parent24492 жив/heartbeat свежий/error=null;новые stderr пустые. Ledger26780.7808с=7.4391/72ч,RAM2.15ГиБ,mmap1.924ГиБ,VRAM89МиБ,диск224.6ГиБ. Здоровая очередь оставлена без правок/рестарта/конкурирующейGPUработы, Test не открыт.

- 2026-10-22T13:23:00+05:00: GOAT Full pointwise T65 seed42 завершён:10эпох/step32620/cursor0/history10,16Adam state, best masked Val.1096410754(epoch3),elapsed1494.0678с. CPU-проверены last/best SHA, finite weights,best=maxVal,report complete/test_evaluated=False. Full Mamba уже epoch4/step11667, parent24492 жив/heartbeat свежий/error=null, launcher stderr пустой; в worker лишь прежнее предупреждение cuBLAS context. Ledger23167.3178с=6.4354/72ч,RAM2.54ГиБ,VRAM750МиБ,mmap1.31ГиБ,диск224.6ГиБ. Завершены3/19голов, сравнение Full-пары ещё не готово, Test закрыт. Никаких правок pinned-кода/данных/config или дополнительных GPU-процессов.

- 2026-10-22T12:53:00+05:00: GOAT baseline Mamba T65 завершена, первая парная проверка готова. Обе головы10эпох/step32620/cursor0/history10; report complete/test_evaluated=False, last/best SHA, finite weights, best=maxVal и optimizer CPU-проверены (Mamba60states,pointwise16). Best masked Val Mamba.1154906463(epoch10) против pointwise.1241014251(epoch7),delta-.0086107788; на этой паре улучшения нет, не считать Test или выводом по трём базам. Elapsed Mamba9652.3387с,control5762.9704с. Full pointwise уже epoch6, parent24492 жив/heartbeat свежий/error=null, текущийworker и launcher stderr пустые; Test marker отсутствует. Ledger21367.049с=5.9353/72ч;RAM2.45ГиБ,VRAM70МиБ,mmap1.31ГиБ,диск224.6ГиБ. Здоровая очередь без правок/перезапуска, завершены2/19голов.

- 2026-10-22T10:23:00+05:00: GOAT baseline pointwise T65 seed42 завершён:10эпох/step32620/cursor0/history10,16Adam state. Report complete/test_evaluated=False, last/best SHA и best=maxVal проверены CPU; best masked Val.1241014251 наepoch7,elapsed5762.9704с. Теперь парная baseline Mamba T65 epoch2/step3882; checkpoint3262/epoch1/cursor0 CPU-прочитан,60Adam state, конечные веса. Parent24492 жив/heartbeat свежий/error=null; новыйlauncher stderr пустой, Mamba stderr содержит лишь известный cuBLAS primary-context UserWarning. Ledger12364.0799с=3.4345/72ч, RAM2.23ГиБ,mmap1.962ГиБ<2,VRAM753МиБ,диск224.6ГиБ. Пока только1/19голов завершена; пользу Mamba не объявлять, Test закрыт. Код/данные/конфиги не менялись, здоровая очередь оставлена без вмешательства.

- 2026-10-22T08:53:00+05:00: GOAT: все3feature report complete, baseline1024/Full256/Truncated1792, по288аудиоверсий; manifest SHA и backbone SHA проверены против frozen_registry. Worker reports подтверждают cache/direct equality и неизменность frozen weights/BN,test_evaluated=False. Начато обучение первой pointwise baseline T65 seed42,epoch3/step8332. Last8000 CPU-прочитан:2полные эпохи,next_batch1476,16Adam state, конечные веса; best masked Val пока.0987320, не итог. Parent24492 жив, heartbeat свежий/error=null, текущийworker и новыйlauncher stderr пустые. Test marker отсутствует. Ledger6959.544с=1.9332/72ч; RAM2.15ГиБ,mmap1.948ГиБ<2,VRAM79МиБ,диск224.6ГиБ. Очередь не менялась/не перезапускалась; после pointwise предусмотрена парная Mamba, не добавлены новые настройки.

- 2026-10-22T08:23:00+05:00: GOAT heartbeat подтвердил завершение всех3баз по5эпох/step17300. CPU-аудит last/best SHA,history5 и best=maxVal успешен; frozen_registry SHA совпадают с best. Valmacroitem F1 baseline.1580816997(epoch4),Full.1574982824(epoch1),Truncated.1469395232(epoch4); это не Test/не результаты Mamba. Reports feature-кэшей baseline1024 и Full256 complete, по288аудиоверсий, прямое извлечение совпало, веса/BN неизменны,test_evaluated=False. Truncated1792-кэш в работе, parent24492 жив/heartbeat свежий/error=null; новый stderr пустой. Ledger5161.779с=1.4338/72GPUч, диск229.6ГиБ, RAM825МиБ. Здоровую очередь не меняли/не перезапускали; Test не открыт, новых моделей вне плана нет.

- 2026-10-22T07:53:00+05:00: GOAT heartbeat: parent24492 жив, статус свежий/error=null, TruncatedFrequencyUNet epoch2/step4109. Завершены baseline и Full: report complete=True/test_evaluated=False; last CPU-прочитаны,5полныхэпох/step17300/cursor0/history5,24/42Adam state, конечные веса; last/best SHA совпали. Best masked Val macro-item F1 baseline.1580816997263, Full.1574982823767. Это Val, не Test/не вывод о полезности Mamba. Все исходные queue registration code SHA проверены без изменений; новый launcher и текущийworker stderr пустые. Ledger3367.1769с=.9353/72GPUч,active=true; диск241.4ГиБ, RAM2.66ГиБ, VRAM176МиБ,mmap1.31ГиБ в лимитах. Здоровую очередь оставили без перезапуска/правок/конкурирующегоGPU; следующая база ещё не завершена, Test не открыт.

- 2026-10-22T07:22:00+05:00: Проверен фактический совместимый resume: parent PID24492, свежий heartbeat/error=null, baseline epoch5/step16459. Новый last_checkpoint step16000/epoch4/next_batch2160 безопасно CPU-прочитан,24Adam state, веса конечны. Это продолжение прежнего v3 с15000, не повтор первых4эпох; исходные SHA/identity не обходились. Новый launcher stderr пустой. Heartbeat goat-mamba снова ACTIVE каждые30мин с актуальным supervision_resume entrypoint/extension; u-net-linknet PAUSED. Очередь оставлена работать, завершение баз/плана не заявляется.

- 2026-10-22T07:21:00+05:00: Лиза спросила, почему работа стоит; подтверждённую безопасную ошибку исправляем и продолжаем. Добавлены только shared_status_reader.py, supervision_resume.py и тесты/probe. Windows reader использует CreateFileW FILE_SHARE_READ|WRITE|DELETE и ограниченный retry временных PermissionError/FileNotFoundError при DrvFS rename; постоянный отказ и невалидный JSON не скрываются. 61CPUтест успешен; реальный WSLwriter/Windowsreader probe1000записей/10337чтений за16.093с успешен. Новый зарегистрированный операционный entrypoint supervision_resume --resume не меняет pinned queue/launcher/worker/engine/backend/config и запросы обучения. Перед стартом проверяет оригинальные SHA, закрепляет собственные SHA+probe, сохраняет аудит checkpoint/request/manifest, требует неактивный ledger. Запуск07:20:50 в том же training_graphs_v3, с сохранённогоstep15000; не новый опыт/не переобучение, бюджет не сброшен. Фактический прогресс и повторное включение heartbeat проверить после старта.

- 2026-10-22T00:31:00+05:00: Heartbeat обнаружил v3 parent state=error, остановка00:20:39. Актуальный traceback: task_launcher_graphs.py:48 читает progress.json через common.read и получает Windows PermissionError. Это повторная DrvFS гонка, теперь на стороне reader; bounded retry writer не устраняет её. Worker stderr пустой, supervisor завершил зависимый процесс. Last checkpoint безопасно CPU-прочитан:epoch4 (четыре полные),next_batch1160,step15000,history1–4,bestVal.1580816997,24Adam state, веса конечны. Статус15028 не checkpoint. Ledger1464.8363с=0.406899/72ч,active=false; старые попытки учтены. По инструкции при повторном сбое goat-mamba PAUSED, без слепого restart и изменения pinned-кода/identity. Требуется проверенное исправление Windows reader и совместимый зарегистрированный переход; базу заново не запускали, Test не открывали, u-net-linknet не возобновляли. Уведомление Лизе однократное.

- 2026-10-22T00:06:00+05:00: Актуальный GOAT v3 parent PID32092 здоров, heartbeat свежий, baseline epoch1/step1345. Last checkpoint step1000/next_batch1000 успешно прочитан безопасным weights_only=True на CPU:24Adam state, веса конечны, версия Torch обычная str. Worker stderr пустой. RAM2.15ГиБ, VRAM338МиБ, mmap875МиБ, диск242.6ГиБ свободен. Общий ledger582.115с=0.1617/72GPUч, включает обе прежние попытки. Heartbeat goat-mamba ACTIVE и обновлён на v3, старый u-net-linknet не менялся. Монитор8765 работает; обучение и наблюдение оставлены автономно, завершение не заявляется.

- 2026-10-22T00:04:00+05:00: GOAT v2 остановился step201: DrvFS PermissionError при atomic replace progress.json, читаемого Windows supervisor. Причина подтверждена traceback; GPU-процесс завершён. Изолированный artifact_io.py повторяет JSON-запись ограниченно20раз, постоянный отказ пробрасывает; исходный audio_utils.py НЕ менялся. Добавлены тесты transient/persistent отказов, всего56успешных. Новый код закреплён отдельной регистрацией training_graphs_v3, старт00:04; обе частичные предыдущие попытки сохранены без переноса checkpoint под новую identity, расход не сброшен. Это технические незавершённые попытки, не готовые научные модели. Актуальный путь heartbeat обновить на v3.

- 2026-10-22T00:03:00+05:00: GOAT masked_v5 допущен; все5preview просмотрены,288кэшей проверены. Отдельная WSL/Mamba-1 установлена. Fused не побитовый; official reference слишком медленный. Новый official_reference_graphs сохраняет официальные уравнения, exact forward/gradient parity, три побитовых повтора и CUDA resume с Adam/Dropout. Пилоты всех3баз и окон1/33/65/129/257 дали допуск38.7066GPUч с30%запасом+1чоценки <66ч. Основная очередь стартовала23:59, но CPU-чтение checkpoint выявило сериализацию TorchVersion, не принятую weights_only. Штатно остановлена step2071; v1/данные/бюджет сохранены, checkpoint под изменённый код не переносился. Исправлена запись версии как str,54CPUтеста и отдельный WSL regression успешны. Новая регистрация training_graphs_v2 и старт баз с нуля00:03, parent PID23196. Старые исходные pinned-модули/опыты не менялись, расход обеих попыток в одном72ч ledger. Новый heartbeat goat-mamba ACTIVE каждые30мин, u-net-linknet PAUSED. Монитор8765 HTTP200. До финальных результатов далеко:3базы+19голов, закрытыйTest после final_registry,bootstrap,аудит/отчёт/PDF QA. RetainedTest3/7player1,покрытие30.1210%,ограничения не снимать.

- 2026-10-19T07:41:00+05:00: По просьбе Лизы добавлен отдельный read-only GPU logger каждые5с, топ5 каждого показателя с Asia/Yekaterinburg timestamps, постоянный samples.jsonl и peaks.json, секундный heartbeat, отдельные stdout/stderr/events/status и штатныйstop. Логирование с07:36:11, Python PID26408; парсинг/N-A/топ5/равенства/ошибочныестроки проверены self-test. Связано с parentqueue: завершает наблюдение после её остановки или48ч. Новый внешний tools/dashboard_gpu.py расширяет прежнюю панель8765: Подробности показывают сейчас/максимум/время и раскрываемыйтоп5, признак устаревания. Проверены JSsyntax, привязка телеметрии и UI/screenshot; исправлена верстка без вложенныхтаблиц. Перезапускался только серверпанели, исходные pinnedprocess_monitor/dashboard_ui/обучение не менялись. Замер overhead: запросnvidia-smi около60–80мс/5с, logger2.53CPUс/233с включаястарт, RAM~365МиБ из-за общих импортов. Не заявляется нулевая нагрузка или непрерывныймаксимум. Samples/peaks сохраняются внеGit, очередь PID22884 продолжает работу.

- 2026-10-18T23:13:25+05:00: Лиза убрала текущую проверку GOAT и попросила продолжать по плану, добавив GOAT в дальнейший план. TRAINING_PLAN дополнен отдельным отложенным этапом: после real_audio_20261018 только подготовка проекта протокола/бюджета, без самовольного запуска GOAT. Проверка загрузки goat остаётся PAUSED. Текущие36 GuitarSet-обучений/45ч и pinned-код/данные/config не меняются. Распаковка/аудит/inference/обучение GOAT сейчас не запускаются.

## 2026-10-18 23:10 +05:00 - Краткая Справка GOAT

По просьбе Лизы подготовлена одностраничная PDF-справка для Вали:
`D:\DATA\GuitarTabsTranscription\reports\goat_brief_20261018\GOAT_brief_for_Valya.pdf`.
Источник: только локальное оглавление GOAT.zip и metadata.csv, без распаковки аудио.
172 элемента,1204 WAV,4 исполнителя, split165/7; для20 элементов пустое поле
fine-aligned MIDI, для6 нет текстовой разметки. Лицензия/выравнивание/целостность
не подтверждались; ограничения явно указаны. PNG страницы визуально проверен,
шрифт от11пт, pdf_checks.json сохранён. Недельная очередь не изменялась.

## 2026-10-11 — Подготовка скачивания GOAT

- Официальный источник: https://zenodo.org/records/15690894, ссылка из
  https://github.com/JackJamesLoth/GOAT-Dataset. Файлы закрыты, требуется
  одобрение доступа; скачивание полного датасета пока не начато.
- Добавлен download_goat.ps1: видимый прогресс, скорость, elapsed/ETA,
  свободный диск, повторные попытки с докачкой, проверка размера и опционального
  SHA256. Целевая папка datasets/GOAT исключена из Git существующими правилами.
- На момент проверки свободно около 281 GiB. Размер файлов GOAT пока неизвестен;
  статистика объема скачиваний Zenodo не является размером датасета.

## Контекст

Проект: GuitarTabsTranscription, новая архитектурная ветка распознавания гитарных
табулатур по аудио. Используются прежние данные SynthTab; история экспериментов
TabCNN находится в отдельном PP-VKL-GuitarTabs. Итерация 0 предоставляет
инфраструктуру PyTorch; итерация 1 добавляет две частотные U-Net и визуализацию.

Данные и артефакты хранятся вне Git. Формат: шесть струн, лады 0–24,
класс тишины 25, шаг 16 мс, порядок струн от шестой к первой.

## 2026-10-11 14:49 +05:00 — Итерация 0: реализация и проверка

- Добавлены audio_utils.py, dataset.py и train_utils.py.
- Реализованы Log Mel-STFT, конвертер JAMS, стабильные splits по композициям,
  memory-mapped кэш, взвешенная сумма шести CE и атомарные чекпоинты.
- Восстановление учитывает следующий батч, порядок выборки и состояния RNG.
- Добавлены README, зависимости и исключения для данных/артефактов.
- Проверен реальный FLAC-трек SynthTab: 10 126 кадров, контекст [1, 256],
  таргет [6]. Артефакты проверки сохранены отдельно в D:/DATA/GuitarTabsTranscription.
- Добавлен отдельный набор acceptance-проверок с временными данными и тестовыми
  моделями. Проверены точное восстановление на CPU, границы нот, смена темпа,
  splits, loss, кэш, несовместимость разметки и сохранность файла при ошибке записи.
- Все 11 acceptance-проверок прошли в Python 3.11.9, PyTorch/torchaudio 2.5.1+cu121.
  Точное восстановление проверено на CPU с dropout и случайностью Python/NumPy.
- Синтаксическая компиляция трёх модулей и тестов прошла.
- Создан публичный репозиторий LizzBizzLol/GuitarTabsTranscription.
- GPU-обучение новой архитектуры и полный preprocessing чанка не запускались.

## 2026-10-11 14:52 +05:00 — Публикация

- Инфраструктура и тесты опубликованы в ветке main публичного репозитория
  https://github.com/LizzBizzLol/GuitarTabsTranscription.
- Локальный репозиторий D:/GuitarTabsTranscription связан с origin/main.
- Ошибка TLS в Windows Schannel устранена выбором OpenSSL для команды push;
  проверка сертификатов не отключалась.

## 2026-10-11 15:00 +05:00 — Итерация 1: модели и визуализация

- Добавлены models.py: FullFrequencyUNet и TruncatedFrequencyUNet с одинаковой
  структурой энкодера, независимыми весами и шестью головами по 26 классов.
- Свертки работают только по частоте; вход [B, 1, 256], выход [B, 6, 26].
- Полная модель: 1 492 764 параметра; усеченная: 311 196 параметров.
- Добавлен visualizer.py: профиль Log-Mel, forward hooks первого и глубокого
  блоков энкодера, тепловые карты. Hooks удаляются при ошибках; режимы модулей
  и статистики BatchNorm сохраняются. Результаты возвращаются на CPU.
- Добавлены Matplotlib, документация и шесть новых тестов. Все 17 тестов прошли
  на CPU, включая проверки итерации 0 и обучение обеих моделей на временных
  синтетических данных с последующим восстановлением завершенного бюджета.
- PNG проверены визуально: реальный звучащий кадр 1303, время 20,848 с,
  первая струна, лад 10. Изображения сохранены вне Git в
  D:/DATA/GuitarTabsTranscription/verification/iteration1_*.png.
- Демонстрационные веса не обучены: карты не подтверждают детектирование тоник
  или обертонов. Полное обучение и подбор гиперпараметров не запускались.
- Формат данных, splits и механизм чекпоинтов не менялись.

## 2026-10-11 15:28 +05:00 — Итерация 1.1: аддитивный энкодер

- В models.py добавлен AdditiveFrequencyEncoder: каналы 64/128/256, два pooling,
  проекции 1x1 и сумма трех карт [B, 256, 64]. Flatten дает 16384 признака,
  шесть независимых Linear возвращают сырые logits [B, 6, 26].
- В комментариях и README пояснено сравнение с конкатенацией тех же карт:
  2 555 904 против 7 667 712 весов голов; проекции добавляют 49 664 параметра.
  Полная модель содержит 2 730 140 параметров, больше прежних двух U-Net.
- Добавлены три теста: точная сумма и размеры, градиенты/ошибки/state_dict,
  интеграция с train_model на временных синтетических данных и восстановление
  завершенного бюджета. Проверены hooks первого и глубокого блоков.
- Все 20 тестов прошли на CPU. Старые архитектуры, данные, visualizer.py,
  train_utils.py и download_goat.ps1 не изменялись в этой итерации.
- Полное обучение, commit и публикация не выполнялись.

## 2026-10-11 15:32 +05:00 — Итерация 1.2: последовательный baseline

- Добавлен TabCNNBaseline: три последовательных блока с каналами 32/64/128,
  Dropout(0.25) и единственный MaxPool после третьей Conv, перед BatchNorm.
  Сквозных связей нет; Flatten дает 16384 признака и шесть голов по 26 logits.
- Все четыре модели принимают [B, 1, 256] и возвращают [B, 6, 26], строки 6→1.
  train_utils.py не менялся, адаптеры не нужны. Baseline: 2 587 548 параметров.
- Добавлены четыре теста: структура/ручной forward, ошибки/state_dict/hooks,
  forward/backward всех моделей по умолчанию и точное восстановление обучения
  всех четырех после первого сохраненного шага. Сравниваются параметры,
  BatchNorm-буферы, optimizer state, история и весь финальный checkpoint на CPU.
- Все 24 теста прошли; синтетические интеграционные проверки не являются
  оценкой качества на реальных splits. README содержит таблицу параметров.
- Это заданный 1D Log-Mel baseline, не точное воспроизведение оригинального TabCNN.
- Три прежние модели и посторонний download_goat.ps1 сохранены без изменений.
  Полное обучение, commit и публикация в GitHub не выполнялись.

## 2026-10-11 15:33 +05:00 — Подготовка публикации итераций 1–1.2

- По запросу Лизы подготовлен общий коммит моделей, визуализации, тестов,
  документации, зависимости Matplotlib и ранее добавленного download_goat.ps1
  для отправки в main репозитория LizzBizzLol/GuitarTabsTranscription.
- Повторно проверен весь набор из 24 тестов; синтаксис PowerShell-скрипта проверен
  парсером без запуска скачивания. Данные, кэш и checkpoint исключены из Git.

## 2026-10-11 15:42 +05:00 — Визуальные схемы архитектур для Вали

- Подготовлены четыре PNG 2880x1620 и общий четырехстраничный PDF (16:9).
  Схемы сверены с models.py: размеры тензоров, pooling, skip-конкатенации,
  аддитивные проекции, головы и число параметров при настройках по умолчанию.
- Артефакты и скрипты генерации сохранены вне репозитория в
  D:/DATA/GuitarTabsTranscription/architecture_diagrams.
- Все страницы итогового PDF отрендерены и проверены визуально; схемы показывают
  структуру моделей, а не результаты обучения. Исходные модели не менялись.

## 2026-10-11 16:03 +05:00 — Подготовка к освобождению места

- Создан D:/Archives/PP-VKL-GuitarTabs-legacy-2026-10-11.zip (72 983 324 байта):
  снимок исходников при коммите d029000, финальные модели и полные checkpoint
  шести основных прогонов, конфиги, JSON/CSV/TXT/log отчеты, pip freeze,
  копии совместимых пакетов amt_tools и guitar_transcription, инструкция RESTORE.md.
- Проверены CRC и SHA-256 сохраненных файлов, загрузка шести моделей на CPU
  и точное совпадение весов с парными checkpoint. Полная оценка на аудио не
  повторялась; для воспроизведения метрик нужны исходные SynthTab-чанки и JAMS.
- Создано независимое окружение D:/GuitarTabsTranscription/.venv: Python 3.11.9,
  torch/torchaudio 2.5.1+cu121, NumPy 2.4.6, Matplotlib 3.11.2, soundfile 0.14.0.
  pip check успешен; все 24 теста прошли уже в новом окружении. CUDA видит
  GTX 1660 Ti; forward/backward всех четырех моделей проверены на GPU.
- Старый репозиторий занимает около 84,3 ГиБ. Исходная папка и SynthTab не
  удалялись; новый проект больше не зависит от старой .venv.

## 2026-10-11 16:50 +05:00 - План и инструменты обучения SynthTab

- Создан TRAINING_PLAN.md: постоянный чек-лист, команды, дисковый резерв
  100 ГиБ, последовательность четырех моделей на каждом чанке и условия перехода.
- Добавлены training_config.json, synthtab_tools.py, experiment_runner.py,
  process_monitor.py и start_process.ps1. Реализованы потоковые CRC/FLAC-проверки,
  явная таблица Windows-имен, безопасная распаковка, докачка с проверкой validator,
  возобновляемая подготовка по трекам и диагностика отказов JAMS.
- train_model сохраняет старое значение API по умолчанию (каждый батч), поддерживает
  пороги 1000 шагов/300 секунд в runner, штатную остановку, best/last, отдельный
  anchor-Val и явный перенос завершенного состояния между чанками. Проверка
  несовместимости обычного resume сохранена; формат labels/splits не менялся.
- Пилот выбирает группы/кадры детерминированно, проверяет saved-step resume,
  уменьшает общий batch при CUDA OOM; пилотные веса не используются в основной
  очереди. Test создается только в режиме итоговой оценки после завершения очереди.
- Мониторы пишут атомарный heartbeat каждые 4 секунды, события и отдельные логи;
  панель read-only слушает 127.0.0.1:8765, браузер обновляется каждые 5 секунд.
  PowerShell запускает независимые скрытые процессы; закрытие панели их не убивает.
- Официальный каталог Box проверен: luthier_pick/part_1_-_1_to_B_C.zip (26,2 GB,
  без последнего подчеркивания) и distortion/semihollow_clean_finger.zip (36 GB)
  доступны в списках. Точный размер в байтах, прямой URL и бюджет будущих загрузок
  еще не закреплены; загрузки этих частей выключены до подтверждения.
- Все 35 тестов прошли в независимой .venv: поврежденные ZIP/FLAC, пропавшая JAMS,
  коллизии, диск, остановка/возобновление preprocessing, все четыре модели между
  периодическими checkpoint и двумя искусственными чанками, полная синтетическая
  очередь и Test, мониторы и read-only HTTP. Проверен синтаксис PowerShell.
  Панель просмотрена в браузере при 1280x800 и 390x844, наложений не обнаружено.
- Реальные полная CRC/декодирование первого чанка, GPU-пилот, большие скачивания
  и основное обучение НЕ запускались. Предварительные 27 297 файлов / 4 554 FLAC
  и совпадение размеров не объявляются подтвержденной целостностью. Пользовательские
  изменения и download_goat.ps1 сохранены; commit/push в этой задаче не выполнялись.

## 2026-10-11 17:05 +05:00 - Запуск проверки первого SynthTab-чанка

- По команде Лизы запущен verify lespaul_clean_both отдельным скрытым процессом.
  Первый старт обнаружил ошибку конфигурации: ZIP содержит корневую папку
  lespaul_clean_both, а существующая распаковка помещена в current_chunk/electric_clean.
  extraction_root исправлен, сверены все 27 297 путей: отсутствующих файлов нет.
- Проверка перезапущена, фактический Python PID 4124; монитор сообщает running/crc,
  успешно прочитано более 1 ГБ. Полный отчет verification.json появится только после
  CRC архива/распаковки, полного декодирования FLAC и проверки пригодности JAMS.
  Ошибка первого запуска сохранена в stderr/events; исходные данные не менялись.
- Подготовка спектрограмм, пилот и основное обучение еще не запускались.

## 2026-10-11 17:10 +05:00 - Стабильный интерфейс монитора

- По замечанию Лизы зафиксированы ширина колонок и высота обычной строки;
  длинные имена файлов ограничены двумя строками, полное имя доступно при наведении.
  Подробности свернуты и сохраняют открытое состояние при обновлении.
- Добавлены явный процент текущего этапа, объем в ГиБ и ETA в минутах/часах;
  для проверки подписаны отдельные этапы CRC и FLAC/JAMS. ETA не выдается
  за время всей проверки: после CRC еще предстоит декодирование.
- Сервер панели сглаживает скорость по окну 30 секунд, сбрасывает оценку
  при смене этапа, регрессии счетчика и длительной паузе. Рабочие status.json
  не изменяются; процесс проверки PID 4124 продолжает работать без перезапуска.
- Перезапущен только HTTP-сервер панели, проверен реальный вид и одинаковые
  размеры шести ячеек при обновлении. Все 36 тестов прошли; после последней
  правки повторно прошел тест процента/ETA, смены этапа и сна компьютера.

## 2026-10-11 17:22 +05:00 - Уведомления, звук и история

- Добавлены уведомления справа снизу о завершении, ошибке и остановке:
  название процесса, время окончания в Asia/Yekaterinburg, длительность,
  закрытие вручную или через 20 секунд. Одновременно показывается до трех.
- Добавлен переключатель звука и тестовый сигнал через Web Audio; аудио
  включается жестом пользователя, при закрытой вкладке не работает.
- История читается инкрементально из events.jsonl через read-only /api/history,
  восстанавливается после перезапуска сервера и сохраняет прежние запуски.
  Просмотренные события запоминаются браузером, старые события не озвучиваются
  при первом открытии. Проверены переключатель, тестовый звук, настоящее
  уведомление от отдельного тестового процесса и появление записи в истории.
- Все 37 тестов прошли, включая историю нескольких запусков, повторные запросы,
  восстановление новым reader и частично записанную строку журнала.
- Реальная проверка первого чанка завершилась в 17:21:11 за 15 мин 33 с:
  CRC 27 297 файлов и декодирование всех 4 554 FLAC успешны. Конвертер JAMS
  допускает 4 517 записей, отклоняет 37; причины остаются в verification.json.
  Пригодное подмножество еще не разрешено, preprocessing и пилот не запускались.

## 2026-10-11 17:34 +05:00 - Разбор отказов и начало подготовки

- Аудит review_synthtab.py прочитал все 4 554 JAMS; все 37 отказов повторились.
  Первичные причины: 14 записей с семью струнами, 13 с ладами выше 24,
  7 с нотами за пределами карты темпа, 3 с конфликтующими ладами.
  Восемь семиструнных записей имеют пустую седьмую струну; ее автоматически
  не удаляем. Исходники, конвертер и контракт целей оставлены без изменений.
- Созданы DATA_REVIEW.md и подробный внешний rejections.json с интервалами,
  строем и дополнительными нарушениями; аудит имеет собственные status/events.
  Подмножество первого чанка (4 517 записей) явно разрешено в config.
- Найдены 123 кластера точных дублей всех представленных партий композиции;
  131 alias объединяет только group_id, не удаляя аудио. Нечеткого сравнения
  названий нет; полностью тихие группы не объединяются. Внешний отчет закреплен
  SHA-256; load_config разрешает mapping до вычисления подписей экспериментов.
  Изменение отчета, неоднозначные aliases и цепочки приводят к ошибке.
- Пройдены все 41 тест, включая повторный аудит реального формата отчета,
  отказ при изменившейся причине отклонения, неизменность источников при анализе,
  вторичные нарушения, точные музыкальные fingerprints и закрепление aliases.
- Запущен независимый prepare первого чанка (launcher PID 20624). Оценка кэша
  50,32 ГиБ при свободных 563,1 ГиБ; резерв 100 ГиБ проверен. Логи и монитор:
  D:/DATA/GuitarTabsTranscription/monitors/prepare/lespaul_clean_both.
  Завершение подготовки не подтверждено; пилот и основное обучение не запущены.
  Первые сотни треков сохранены, stderr пустой; monitor PID 5212.

## 2026-10-11 17:42 +05:00 - Параллельные чанки и очистка панели

- Добавлены атомарные resource leases под OS file lock: разные чанки могут
  обрабатываться параллельно, одинаковый чанк и эксклюзивное обучение блокируются.
  Старый workflow.lock распознается по живому monitor PID; подготовка первого
  чанка (PID 5212) продолжилась без перезапуска. Неизвестный legacy PID блокирует
  запуск консервативно; мертвые leases очищаются при следующей регистрации.
- Запущен ingest второго чанка peregrine_clean_neck (monitor PID 7364,
  launcher PID 18172): после распаковки автоматически выполняется полная
  CRC/FLAC/JAMS-проверка. Собственные журналы и мониторы для обоих этапов;
  ошибка или остановка прекращает цепочку. Подготовка разметки второго чанка
  и обучение автоматически не запускаются. Распаковка требует 30,21 ГиБ,
  перед стартом свободно около 543,8 ГиБ; резерв 100 ГиБ сохраняется.
- notification_test перенесен за пределы monitors в monitor_archive,
  а прежний ошибочный запуск проверки первого чанка скрыт по точному event ID
  через hidden_events.json. Исходный журнал с ошибкой сохранен; успешная проверка
  и новые события видны. Перезапущен только сервер панели; API подтвердил очистку.
- Все 45 тестов прошли: совместимость с живым старым процессом, эксклюзивность,
  stale lease, освобождение при исключении и скрытие событий без удаления журнала.
- Дополнительный тест ingest подтвердил последовательность extract/verify и
  остановку при ошибке. На реальной распаковке обнаружена Windows WinError 5:
  атомарная замена status.json была кратко заблокирована при работе панели.
  Панель переведена на чтение с FILE_SHARE_DELETE; атомарная запись повторяет
  только краткие Windows access/sharing errors до ограниченного порога.
  Постоянная ошибка по-прежнему останавливает процесс, старый файл сохраняется.
  Сервер перезапущен, ingest возобновлен по уже распакованным файлам с CRC-проверкой.

## 2026-10-11 17:48 +05:00 - Проверка параллельного запуска

- Все 49 тестов прошли, включая ingest end-to-end, временный отказ rename,
  постоянный отказ с сохранением старого файла и закрытие Windows reader
  до декодирования JSON. Повторяются только WinError 5/32/33, остальные ошибки
  не маскируются. Число повторов ограничено десятью.
- Живой монитор подтвердил: первый prepare около 64%, распаковка второго
  около 42%; оба без ошибок. Возобновленный ingest PID 14548 (launcher 28960).
  Полная проверка второго начнется после распаковки, обучение пока не запускалось.
- Исправленный ошибочный старт ingest также скрыт из истории по точному ID
  как артефакт настройки; исходные логи сохранены. Новые ошибки не скрываются
  автоматически. В панели нет теста уведомлений и уже устраненных ошибок.

## 2026-10-11 18:08 +05:00 - Акустическая загрузка и вкладки монитора

- По запросу Лизы в панели добавлены вкладки Активные/История. Активная вкладка
  содержит только running/waiting; завершенные, остановленные и ошибочные
  запуски уходят в историю. Переключение доступно клавиатурой; выбранная вкладка
  и открытые подробности сохраняются при обновлении. Уведомления работают в обеих.
- Новые terminal events сохраняют финальный snapshot. Для прежних журналов
  metadata используется только при совпадении запуска; исчезнувший без terminal
  event процесс получает устойчивую запись ошибки в истории.
- box_source.py разрешает настоящее sharedName официальной папки (vanity
  SynthTab-Full не подходит для прямого скачивания). Подтверждены Range, точный
  размер 28 099 727 486, SHA-1 и версия файла. По удаленному каталогу ZIP:
  18 292 файла, 2 797 FLAC, распаковка 28 093 737 674 байта.
- Без ETag докачка Box разрешается только при неизменной официальной версии,
  размере и SHA-1; весь архив проверяется по SHA-1 до переименования .part.
  При изменении версии или хеш-ошибке процесс останавливается. Общая политика
  HTTP-валидаторов не ослаблена, токены не сохраняются. Пройдены все 56 тестов.
- Запущена фоновая загрузка luthier_pick_part1 (monitor PID 20436,
  launcher PID 10148). При старте свободно 482,5 ГиБ; общий бюджет около
  365,3 ГиБ включает ZIP, точную распаковку, кэш-бюджет 150 ГиБ, временные
  файлы 8 ГиБ, очередь 55 ГиБ и обязательный резерв 100 ГиБ. Кэш-бюджет
  пересчитать по длительностям после проверки аудио. Новое обучение не включено.
- Первый preprocessing завершен в 17:57:51: manifest.complete=true, 4 517
  записей. Второй integrity завершен в 18:05:49: все 4 554 FLAC целостны,
  4 517 аннотаций допустимы, 37 отказов еще не рассмотрены для этого чанка.
  Пилот и основное обучение не запускались.

## 2026-10-11 19:06 +05:00
- Подробности истории монитора переведены в читаемую сводку: начало,
  завершение, длительность, результат, объем работы, свободное место и журнал.
  Исходный JSON сохранен в отдельном закрытом блоке технических данных.
- Параллельно акустической загрузке запущен и завершен разбор второго чанка
  peregrine_clean_neck (26 секунд): 4 517 допустимых треков, 37 отказов:
  14 по числу струн, 13 по ладам, 7 по покрытию темпа, 3 по конфликтам.
  Найдено 123 группы точных дубликатов. Данные не исправлялись; разрешение
  подготовки второго чанка и конфигурация обучения не менялись.
- Пройдены все 56 тестов. Читаемая сводка проверена в браузере; фоновая
  загрузка не прерывалась при перезапуске только сервера панели.

## 2026-10-11 19:14 +05:00
- По разрешению Лизы запущен preprocessing peregrine_clean_neck: 4 517
  пригодных треков; 37 отказов исключены целиком, исходники сохранены.
  accept_rejected_annotations=true только после рассмотренного отчета.
  Сопоставление дубликатов второго чанка точно совпало с закрепленными aliases.
- Параллельный read-only audit_splits.py проверил проверенные треки обоих
  чанков и доступные snapshots manifests: 3 785 канонических групп,
  утечек нет; в каждом чанке Train/Val/Test = 3 605/445/467 треков.
  Отчет: D:/DATA/GuitarTabsTranscription/audits/splits.json. Второй manifest
  еще строится; аудит не выдает его за завершенный. У каждого процесса
  собственные status.json, события и stdout/stderr. Загрузка продолжается.

## 2026-10-11 19:31 +05:00
- Проверено железо: Ryzen 5 5600, 6 ядер/12 потоков, RAM около 32 ГиБ
  (свободно 16,2 ГиБ), GTX 1660 Ti 6 ГиБ; перед запуском около 420,5 ГиБ
  свободного диска. Акустический ZIP скачан и прошел SHA-1.
- Запущена цепочка ingest luthier_pick_part1 параллельно prepare Peregrine.
  После распаковки автоматически идет CRC всех файлов, декодирование FLAC
  и проверка JAMS. Автоматической подготовки акустических labels нет.
- inspect_source.py проверил официальный каталог semihollow_clean_finger:
  ZIP 38 624 178 366 байт, распаковка 39 510 042 047, 34 000 entries,
  4 990 FLAC. При консервативных бюджетах кэшей 150 ГиБ для обоих новых
  чанков требуется 458 438 176 391 байт плюс резерв 100 ГиБ; места пока
  недостаточно. Полная загрузка четвертого архива не запускалась.
- pilot_when_ready.py запущен отдельным ожидающим процессом. После успеха
  двух активных цепочек данных запустит только GPU-пилот на первом чанке,
  без основного обучения; отказ зависимости отменяет запуск. Сохраняются
  эксклюзивная блокировка и мониторы пилота. Добавлены тесты каталога,
  бюджета, несовпадения имени и ожидания/ошибки зависимостей.
- Пройдены все 60 тестов; ожидающий пилот и оба data-процесса видны в
  локальной панели. Параллельная распаковка снизила скорость preprocessing;
  дальнейшие тяжелые операции на диск до окончания этих этапов не добавлены.

## 2026-10-11 20:36 +05:00
- Исправлен строгий CUDA backward TruncatedFrequencyUNet: adaptive pooling
  через целочисленные floor/ceil границы и slice mean. Детерминированность
  не ослаблена; параметры и state_dict не менялись. CPU output/gradient,
  неделимые размеры и реальный CUDA backward проверены тестами.
- Исправлен прогресс после completed resume пилота. Новые попытки получают
  time_ns ID, отдельные отчеты с Val-метриками; старые директории сохранены.
  После успешных 63 тестов запущен новый пилот, PID 28496.
- Read-only review Luthier завершен: 2 783 пригодных трека, 14 отказов,
  64 группы точных дубликатов; исходники не менялись, чанк не включен.
- Из 27 872 622 проверенных кадров рассчитан acoustic features+labels:
  около 27,8 ГиБ payload, 29,2 ГиБ с 5% накладных расходов плюс 8 ГиБ temp.
  Измеренный бюджет будущих операций 287 748 786 521 байт плюс резерв
  100 ГиБ помещается в 407 621 099 520 свободных байт с запасом около
  11,6 ГиБ. Следующая загрузка и основное обучение не запускались.
- После добавления проверки измеренного бюджета и completed-resume прогресса
  пройдены все 64 теста. Новая попытка пилота продолжается без ошибок.

## 2026-10-11 20:45 +05:00
- По просьбе Лизы панель обновляется раз в секунду вместо пяти. Добавлен
  in-flight guard с finally: медленные и неудачные запросы не накапливаются
  и не блокируют последующие обновления. Перезапущен только сервер панели,
  пилот не прерывался. Пройдены 7 релевантных тестов монитора/download.
- Текущая новая попытка: baseline и полный U-Net завершены, усеченный
  U-Net проходит реальные GPU-батчи без прежней ошибки; Additive ожидает
  своей очереди. Полный успех всех четырех моделей пока не подтвержден.

## 2026-10-11 20:53 +05:00
- Закрыта оставшаяся приемка предыдущей задачи: новая попытка пилота
  1791732910767287800 успешно завершила все четыре модели с batch size 256
  за 955,92 с. Итоговые checkpoint каждой модели: epoch=1, next_batch=0,
  одна завершенная эпоха, optimizer state присутствует, все веса конечны.
  Подпись config совпадает с актуальной; отдельный отчет сохранен.
- Pilot active F1 по порядку моделей: 0,4401 / 0,5003 / 0,3659 / 0,4659.
  Грубая экстраполяция пяти эпох первого чанка: 18,89 / 18,22 / 17,22 /
  16,12 суток (сумма 70,46). Перед длительным стартом нужно профилирование
  pipeline; причиной может быть LRU thrashing, пока без замера это гипотеза.
- Предыдущий план выполнен: pooling исправлен, 64 теста пройдены, пилот
  проверен для всех моделей, разбор Luthier и дисковый бюджет завершены.
  Main training, новая загрузка и параллельные GPU-обучения не запущены.
- По просьбе Лизы правило продолжать остальные совместимые задачи при
  дополнительных сообщениях сохранено в C:/Users/Liss/Documents/AGENTS.md.

## 2026-10-11 21:00 +05:00
- Начато выполнение согласованного плана профилирования: исходные замеры,
  bounded mmap-LRU, проверка эквивалентности, сравнение двух диагностических
  процессов с последовательным запуском. Main training и загрузки запрещены
  в рамках этого этапа; результаты и журналы сохраняются вне Git.

## 2026-10-11 21:13 +05:00
- Диагностика 1791734889002143100: исходные 64 батча baseline заняли
  132,685 с, из них загрузка/проверки 120,523 с и вычисления 12,131 с.
  Зафиксировано 8585 промахов LRU и 17170 загрузок тензоров.
- LRU64 с лимитом 2 ГиБ: тот же проход 28,637 с, промахов после прогрева
  нет; начальные и итоговые веса совпали точно. RAM около 1,20 ГиБ.
  Это ускорение ограниченного пилота, не прогноз для всех 3605 Train-треков.
- Набор из 69 тестов успешно завершен. Windows-fixture изменения mmap-файла
  исправлен: проверяется смена mtime без недопустимого усечения живого mapping.
- Добавлено распространение штатной остановки пилота на дочерние модели.
  Диагностика продолжает проверку validated-cache и параллельных пар;
  основное обучение и загрузки не запускались.

## 2026-10-11 21:17 +05:00
- Все 71 тест пройдены после расширения приемки: exact CPU resume также
  сравнивает optimizer state и историю; проверены одноразовые claims дочерних
  заданий, остановка пары и передача остановки родителя модели пилота.
- Выбран validated-cache: 64 батча baseline за 24,065 с против 132,685 с,
  одинаковые начальные/итоговые веса. Ограничения RAM соблюдены.
- Четыре последовательных замера: 24,35 / 24,88 / 24,74 / 23,73 с;
  общее время вместе с инициализацией процессов 187,20 с.
  Первая пара запущена под эксклюзивной блокировкой диагностического родителя.
- В панели добавлены русские названия диагностических процессов/этапов;
  перезапущен только сервер панели, текущая диагностика продолжила работу.
  README и постоянный план дополнены командами запуска/остановки и ограничениями.

## 2026-10-11 21:18 +05:00
- Две диагностические пары завершены без OOM. Общее время 105,639 с против
  187,195 с последовательного режима: сокращение 43,6%, порог 15% пройден.
  Начальные и итоговые веса (включая BN buffers) всех моделей точно совпали.
  Минимум свободной VRAM 4596 МиБ, RAM каждого процесса около 1,20-1,24 ГиБ.
- Параллельный режим рекомендован для измеренной ограниченной работы;
  обычная очередь обучения остается последовательной и не обходит блокировку.
  Автоматически запущен новый полный пилот четырех моделей с validated-cache.
- Повторная просьба обновлять панель раз в секунду учтена: интервал 1000 мс
  сохраняется, одновременно незавершенные запросы не дублируются.

## 2026-10-11 21:23 +05:00
- Усилена проверка границы эпохи: identities уже загруженных feature-cache
  сверяются сразу, а не только при следующем доступе. Mutation-test проверяет
  аудио, labels, JAMS и features как на LRU-hit, так и на границе эпохи.
- Отдельно пройден тест served HTML: setInterval(refresh,1000) и защита
  refreshInFlight присутствуют. Работающий пилот не перезапускался.
- Две модели нового пилота завершены, Truncated заканчивает эпоху;
  Additive остается в очереди. Итоговый успех всех моделей еще не заявлен.
- По дополнительной просьбе включен уже установленный Caveman Lite;
  предпочтение сохранено в общем AGENTS.md. Диагностика не остановлена.

## 2026-10-11 21:27 +05:00
- Профилирование 1791734889002143100 полностью завершено за 1014,10 с.
  Новый пилот 1791735492669149100 завершил все четыре модели за 419,38 с,
  batch size 256. Каждый checkpoint: epoch=1, next_batch=0, одна эпоха.
- С предыдущей успешной попыткой точно совпали веса, BN buffers, optimizer
  state и вся история каждой модели. F1: 0,4401 / 0,5003 / 0,3659 / 0,4659.
  Время моделей: 93,140 / 95,937 / 93,891 / 90,594 с.
- Выбранные настройки LRU64 / 2 ГиБ / validation reuse закреплены в
  training_config.json после успешной приемки; config_digest нового пилота
  совпадает с load_config. API defaults сохранены, датасет/порядок не менялись.
- Повторно пройден весь набор: 71 тест за 31,51 с. Дочерние процессы
  завершены, эксклюзивная блокировка освобождена. Панель остается доступной.
- Линейный прогноз последовательных пяти эпох Les Paul пересчитан:
  7,115 / 7,328 / 7,172 / 6,920 суток (сумма 28,535). Это предварительная
  экстраполяция ограниченного рабочего набора, не надежный срок полного Train.
  Параллельные пары ускорили измеренную работу на 43,6%; обычная очередь
  пока последовательная, перенос этого выигрыша на полный бюджет не доказан.
- TRAINING_PLAN.md и README обновлены; отчеты/старые пилоты сохранены вне Git.
  Main training, Test, новые загрузки, commit и push не запускались.

## 2026-10-11 21:40 +05:00
- Реализуется согласованная последовательная очередь benchmark: полный
  рабочий набор Train Les Paul, 4096 кадров прогрева и 16384 измеряемых.
  Val выбирается отдельно, Test не используется. Настройки эксперимента не меняются.
- Добавлены батчевое чтение с восстановлением исходного порядка и отдельный
  lossless mmap-кэш Train/Val: шарды до 1 ГиБ, LRU до 2 ГиБ, SHA-256,
  identities исходников, возобновление по завершенным шардам и резерв 100 ГиБ.
- Каждый вариант запускается отдельным процессом под эксклюзивной блокировкой.
  Completed receipts привязаны к коду/настройкам/данным; незавершенные замеры
  перезапускаются с исходных весов. Добавлены AMP/GradScaler и отдельный учет OOM.
- Мониторы публикуют статус раз в секунду; панель сохраняет секундный polling.
  Сначала выполняются тесты, реальная очередь пока не запущена.

## 2026-10-11 21:44 +05:00
- Полный набор из 80 тестов пройден. Дополнительно подтверждены точные
  градиенты/веса/optimizer state батчевого загрузчика на временных данных,
  mmap границы/дубликаты/лимиты/повреждение, возобновление упаковки и receipts.
- Реальная очередь benchmark запущена после тестов. 41 задание выполняется
  последовательно, каждый в отдельном процессе; результирующие сравнения
  пока не готовы. Основной config, pilot results и checkpoint не менялись.
- Перезапущен только сервер панели для новых названий и секундного heartbeat.
  План и README дополнены командами запуска/остановки, местом отчетов и
  условиями приемки. Продолжение очереди не требует участия агента.

## 2026-10-11 21:49 +05:00
- После штатной остановки первого подготовительного запуска уточнены подписи
  загрузчика/batch/FP32-AMP в панели и единицы кадров; очередь заново запущена
  с актуальной подписью кода, предыдущие журналы сохранены, задания не отменены.
  Новый родитель PID 31144, первый worker PID 28532; оба работают.
- На реальных данных baseline завершил 16 CPU-батчей и 16 GPU-шагов без ошибки;
  полный замер еще выполняется. Статус первого запуска сохранен как stopped.
- Дополнительно пройдена exact CPU-проверка восстановления диагностического
  FP32-шага с батчевым чтением, RNG, optimizer и scaler state (сверх набора 80).
- Все остальные задания остаются в автономной последовательной очереди.
  Итоговая матрица и рекомендации пока НЕ готовы; основной эксперимент,
  Test и новые загрузки не запускались. Результаты появятся после завершения
  очереди в benchmark_result.json и benchmarks/<id>/report.json.

## 2026-10-12 01:17 +05:00
- Панель переименована в GuitarTabs. Для очередей с редкими завершениями
  добавлены приблизительная скорость по среднему времени этапов и остаток;
  медленные скорости отображаются за минуту или час, а не как 0.0 в секунду.
- Представление вынесено в dashboard_ui.py, launcher панели обновлен.
  Контрольная подпись работающего benchmark не изменена. Перезапущен только
  HTTP-сервер панели; родитель и дочерние замеры продолжают работу.
- Два целевых теста пройдены. Исходное название датасета SynthTab и пути
  данных не менялись; речь только о названии панели проекта.

## 2026-10-12 21:34 +05:00
- По просьбе Лизы запущена панель GuitarTabs; HTTP 200 на 127.0.0.1:8765.
- Подтверждено завершение benchmark: 41/41, complete=true, без ошибки
  родителя; продолжительность 3 ч 46 мин 27 с. Выбран packed mmap:
  сумма измеренных проходов четырех моделей 171.71 с против 439.55 с
  текущего validated (около 2.56 раза). Конфигурация не изменена автоматически.
- Основное обучение по-прежнему не запущено: были только пилоты и диагностика.
  Обсуждается меньший development set для первичного сравнения архитектур;
  утверждение о его сбалансированности требует проверки состава и разметки.

## 2026-10-12 21:57 +05:00
- Реализованы dev_workflow.py, research_report.py и training_artifacts.py;
  launcher поддерживает dev/report, новые процессы видны в панели.
- Официальный SynthTab_Dev.zip скачан (822 158 849 байт, SHA-1
  a2235f2c8eedc2bfa9355dc93428df161675ae44), распакован. CRC и полное
  декодирование всех 171 FLAC прошли. Для Fuel - Hemmorage отсутствует JAMS:
  сначала подготовка явно остановлена, затем Лиза разрешила исключить
  этот целый трек. Разметка Full не подставляется, исходники не меняются.
- Допустимы 168 записей, всего 3 отказа, включая missing JAMS; feature/label
  cache ожидается около 1.97 ГиБ. Аудит Dev/Full еще выполняется.
- Отчет REPORT.md и 12 PNG сохранены вне Git в reports/diagnostics_17f2895a45c4:
  скорость пяти загрузчиков, batch/AMP, чтение/вычисления, шаговые loss,
  одноэпоховые пилоты и feature maps всех моделей на одном Val-кадре.
  PNG визуально проверены, источники и индекс сохранены. Упаковка стоила
  319.14 с сверх измеряемых проходов. Основное обучение не запущено.
- Callback будущего обучения экспортирует реальные эпохи loss/F1 и общий
  график одинакового эксперимента; фиксированные звучащие Val-примеры
  могут экспортироваться до обучения и после эпох. Режимы/BN/RNG проверены.
- Первый полный тестовый прогон выявил ошибку artifact cohort на mock chunk
  без manifest; исправлена, целевой тест пройден. Повторный полный прогон
  выполняется; успешное завершение еще не заявлено.

## 2026-10-12 22:00 +05:00
- Подготовка Dev завершена: complete=true, 168 допустимых записей,
  Train/Val/Test 134/17/17; групп 132/17/17, кадров 1572472/200261/203763.
  Все 171 FLAC декодированы; исключены Fuel без JAMS (с разрешения Лизы),
  Masacre и Cannibal Corpse со string_index=7. Ноты и исходники не менялись.
- Аудит нашел 63 компонента совпадений с Full, конфликтов splits нет;
  точные совпадения учтены при канонизации групп. Утечек между Dev splits нет.
- 8.784 ч допустимого аудио, labels/features около 1.973 ГиБ;
  тишина 76.93% позиций. Равномерный баланс классов не подтвержден.
  Сохранены DEV_REPORT.md, распределение PNG, Val-примеры и неактивный
  training_config.proposed.json. budget.json явно отмечен как экстраполяция,
  а не Dev-замер; основной config не изменен, обучение не запущено.
- Повторный полный набор из 86 тестов пройден (exit 0), в том числе
  CRC/missing JAMS, batch order, resume и отсутствие изменений RNG/BN
  при экспорте картинок. Изображения визуально проверены. Монитор открыт
  в браузере, скриншот verification/dev_monitor.png сохранен.
- Дополнительно после полного набора пройдена целевая проверка, что
  идентичные Dev/Full части в разных Full splits останавливают подготовку;
  проверены итоговый complete manifest и отсутствие пересечений Dev групп.
## 2026-10-12 22:18 +05:00 — Dev-пилот

Добавлена отдельная команда dev_pilot и мониторинг упаковки/эквивалентности/моделей.
PackedDataset получил контракт обучения и проверку неизменности manifest.
Добавлены детерминированные выборки полного Dev Train/Val и отдельные артефакты.
Проверяется точное CPU-обучение и resume; полный набор тестов выполняется.
Full, Test и настройки основного эксперимента не менялись.

## 2026-10-12 22:24 +05:00 — Dev-пилот завершен

Попытка 1791825566421807200: четыре модели, batch 256 FP32, без OOM, 258 с.
32768 Train/8192 Val кадров охватывают 132/17 групп. Все выбранные примеры
точно совпали с исходным загрузчиком. CPU-тест всех архитектур подтвердил
совпадение весов, BN, optimizer и истории, включая остановку/resume.
GPU: каждая модель проверила первый сохраненный шаг и завершенный бюджет.
F1 baseline/Full/Truncated/Additive: 0.3450/0.4128/0.3083/0.4120.
Предварительно пять полных Dev-эпох всей очереди: 8.23 ч Train и 12.16 мин Val,
checkpoint/PNG отдельно. Короткая выборка не гарантирует срок или качество.
Сохранены реальные шаговые loss, эпохальные точки, общий PNG и карты
одинаковых Val-примеров до/после. PNG визуально проверены без наложений.
Full сохранен; основное обучение и Test не запускались.
Итоговая проверка: все 90 тестов прошли за 102.209 с; полный вывод сохранен
в dev/pilots/1791825566421807200/tests.log. Сохранены 37 PNG и индекс артефактов.
Монитор показывает успешное завершение всех этапов в истории; активная очередь пуста.

## 2026-10-12 22:39 +05:00 — Основная Dev-очередь

Добавлены dev_train, отдельная активная конфигурация и experiment_id для resume.
Допуск сверяет успешный Dev-пилот, manifest/выборки, архитектуры и Adam-настройки;
эксперимент фиксирует хэши кода, исходники и packed manifest. Full не меняется.
Очередь: четыре модели последовательно, пять полных эпох, batch 256 FP32.
Добавлены измерения фаз, памяти, ETA эпохи/очереди, epoch PNG и JSONL loss.
CPU-проверки пяти эпох, остановки/resume и завершенного бюджета прошли;
полный набор и дополнительные проверки допуска выполняются перед GPU-запуском.
Test не используется; резерв 100 ГиБ, автоматического снижения batch нет.

## 2026-10-12 22:45 +05:00 — Запуск основной Dev-очереди

Полный набор: 94 теста прошли за 159.106 с. Дополнительная проверка последних
правок: четыре Dev-теста прошли за 69.435 с; проверка панели также успешна.
Логи: D:/DATA/GuitarTabsTranscription/dev/dev_train_tests.log и
dev_train_targeted_tests.log. Допуск реальных данных подтвердил пилот
1791825566421807200 и полный объем Train/Val. Запущен эксперимент
dev_fp32_seed42_20261012 через скрытый фоновый launcher.
Статус запуска не означает завершение: пять эпох каждой модели еще выполняются.
Checkpoint, результаты и PNG: dev/experiments/dev_fp32_seed42_20261012.
События эпох и завершения автоматически дописываются в этот журнал.


- 2026-10-12T23:09:07+05:00: Dev TabCNNBaseline: epoch 1/5; Val active F1 0.4007.

- 2026-10-12T23:31:37+05:00: Dev TabCNNBaseline: epoch 2/5; Val active F1 0.3867.

- 2026-10-12T23:54:34+05:00: Dev TabCNNBaseline: epoch 3/5; Val active F1 0.3864.

- 2026-10-13T00:16:51+05:00: Dev TabCNNBaseline: epoch 4/5; Val active F1 0.3945.

- 2026-10-13T00:33:11+05:00: Добавлен и запущен dev_after_training.py: отдельный CPU-процесс ожидает завершения Dev-очереди, проверяет last/best checkpoint и истории пяти эпох, собирает отчёт и индекс картинок. При ошибке обучения сохраняет failure.json. Test и новое обучение не запускает. Проверены компиляция, отказ при неполном отчёте и статус waiting; обучаемый код не изменён. Результат будет в dev/experiments/dev_fp32_seed42_20261012/post_training. CUDA подтверждена активной конфигурацией.

- 2026-10-13T00:39:21+05:00: Dev TabCNNBaseline: epoch 5/5; Val active F1 0.3960.

- 2026-10-13T01:02:24+05:00: Dev FullFrequencyUNet: epoch 1/5; Val active F1 0.3904.

- 2026-10-13T01:24:44+05:00: Dev FullFrequencyUNet: epoch 2/5; Val active F1 0.3778.

- 2026-10-13T01:46:53+05:00: Dev FullFrequencyUNet: epoch 3/5; Val active F1 0.3679.

- 2026-10-13T02:08:53+05:00: Dev FullFrequencyUNet: epoch 4/5; Val active F1 0.3781.

- 2026-10-13T02:30:53+05:00: Dev FullFrequencyUNet: epoch 5/5; Val active F1 0.3698.

- 2026-10-13T02:52:19+05:00: Dev TruncatedFrequencyUNet: epoch 1/5; Val active F1 0.4037.

- 2026-10-13T03:13:40+05:00: Dev TruncatedFrequencyUNet: epoch 2/5; Val active F1 0.3795.

- 2026-10-13T03:35:03+05:00: Dev TruncatedFrequencyUNet: epoch 3/5; Val active F1 0.3721.

- 2026-10-13T03:56:28+05:00: Dev TruncatedFrequencyUNet: epoch 4/5; Val active F1 0.3697.

- 2026-10-13T04:17:53+05:00: Dev TruncatedFrequencyUNet: epoch 5/5; Val active F1 0.3769.

- 2026-10-13T04:39:03+05:00: Dev AdditiveFrequencyEncoder: epoch 1/5; Val active F1 0.3855.

- 2026-10-13T05:00:00+05:00: Dev AdditiveFrequencyEncoder: epoch 2/5; Val active F1 0.3736.

- 2026-10-13T05:20:55+05:00: Dev AdditiveFrequencyEncoder: epoch 3/5; Val active F1 0.3698.

- 2026-10-13T05:41:49+05:00: Dev AdditiveFrequencyEncoder: epoch 4/5; Val active F1 0.3790.

- 2026-10-13T06:02:42+05:00: Dev AdditiveFrequencyEncoder: epoch 5/5; Val active F1 0.3744.

- 2026-10-13T06:02:42+05:00: Dev experiment dev_fp32_seed42_20261012 completed: four models, five epochs each; no Test.

- 2026-10-13T06:53:22+05:00: Подготовлен PDF-отчёт для Вали: 11 страниц, условия Dev-эксперимента, таблица Val-метрик, ресурсы, реальные кривые эпох/шагов всех четырёх моделей, карты признаков до обучения и после пятой эпохи, ограничения и источники. Текст не меньше 11 пт; подписи графиков 12 пт. PDF отрендерен, все страницы визуально проверены; минимальный извлечённый размер текста 11 пт. Отчёт и воспроизводимый скрипт сохранены вне Git в dev/experiments/dev_fp32_seed42_20261012/post_training/output/pdf. Исходные артефакты не изменены.

- 2026-10-14T22:34:50+05:00: В TRAINING_PLAN.md добавлен постоянный чек-лист «Диагностика После Dev: Задачи По Обсуждению С Валей»: покадровый вход, шесть голов и объяснения по струнам, ошибки Val, данные/eval/BatchNorm, первоисточники, контролируемые эксперименты, GuitarSet/GOAT. Зафиксированы порядок, ограничения Test, мониторы и отчётные артефакты. Это запись плана, без запуска новых процессов или изменения моделей.

- 2026-10-14T22:53:36+05:00: Добавлены dev_diagnostics, отчётный модуль и источники, CLI/launcher, секундные мониторы очереди/подзадач и тестов. Все 100 тестов прошли за 168,122 с; новая диагностика проверяет точный packed-вход, JAMS, группы/дубли, best/last по каждой струне, eval/RNG/BN и маскирование 32 диапазонов по 8 Mel-бинов. Панель запущена на 127.0.0.1:8765, очередь valya_20261014 запущена отдельно; запуск не означает завершение. Модели/веса/данные не менялись, Test и обучение не запускаются. Для PDF в .venv добавлены reportlab и pymupdf из PyPI. Подтверждены 8 эпох оригинального TabCNN; конкретная U-Net до 100 эпох пока не установлена. Лиза уточнила будущие кандидаты U-Net++ и LinkNet, без автоматической реализации.

- 2026-10-14T22:56:44+05:00: Dev diagnostics valya_20261014 completed; outputs D:\DATA\GuitarTabsTranscription\dev\diagnostics\valya_20261014; no training or Test.

- 2026-10-14T23:00:53+05:00: Реальная диагностика завершена: 11 этапов за 186,43 с; восемь best/last оценок воспроизвели метрики, JAMS и packed сравнение прошли на полном Train/Val, исходные checkpoint SHA-256 не изменились. Повторный запуск за 34,85 с переиспользовал 10 расчетных задач и пересобрал отчет. PDF на 15 страниц (минимальный текст 11 пт) и 84 PNG визуально проверены, источники в image_index.json. Train/Val: 76,47%/81,11% тишины, 24/11 тембров; две группы дублей аннотаций внутри splits, без утечки, точных дублей аудио нет. Пункты плана отмечены по выполненным проверкам. Физическая слышимость каждой ноты не доказана; конкретная ссылка на U-Net до 100 эпох остается открытой. Ни новое обучение, ни Test не запускались.

- 2026-10-14T23:07:12+05:00: По просьбе Лизы параллельно запущена официальная загрузка GuitarSet: annotation.zip и audio_mono-mic.zip (696 060 555 байт суммарно). Метаданные и MD5 подтверждены через Zenodo API; свободно 328,1 ГиБ, сохранен резерв 100 ГиБ и 4 ГиБ оценочного бюджета подготовки. Загрузчик использует существующую докачку и отдельные секундные мониторы, проверяет MD5 и полный ZIP CRC, исходники хранит отдельно в D:\DATA\GuitarTabsTranscription\guitarset. Annotation уже скачан и проверен, mono-mic грузится; запуск не означает завершение обоих архивов. Распаковка, preprocessing и обучение автоматически не запускаются. Новый тест проверки checksum/CRC/остановки прошел.

- 2026-10-14T22:59:29+05:00: Dev diagnostics valya_20261014 completed; outputs D:\DATA\GuitarTabsTranscription\dev\diagnostics\valya_20261014; no training or Test.

- 2026-10-14T23:19:30+05:00: GuitarSet mono-mic and annotations downloaded; official MD5 and ZIP CRC passed. Not extracted or trained.

- 2026-10-14T23:35:02+05:00: GuitarSet prepared: 221 accepted, 139 rejected/quarantined; no splits, training or evaluation.

- 2026-10-14T23:38:58+05:00: Dev audio/error evidence audio_valya_20261014: 15 clips; no training or Test.

- 2026-10-14T23:41:31+05:00: GuitarSet prepared: 357 accepted, 3 rejected/quarantined; no splits, training or evaluation.

- 2026-10-14T23:46:00+05:00: Реализованы отдельные guitarset_prepare, dev_error_examples и dev_lr_trial, CLI/launcher и scoped CPU-блокировка для независимой подготовки GuitarSet. Полный набор: 107 тестов за 246,239 с. После разрешения Лизы добавлена и отдельно проверена погрешность конца ноты <= половины исходного сэмпла только без изменения границы кадров; JAMS/времена не меняются, labels не обрезаются. GuitarSet prepared_precision_v2: 357 принятых, 3 карантинных, 680553 кадра; предыдущая строгая подготовка сохранена. Dev audio_valya_20261014: 15 клипов, listen.html, JSON/PNG/PDF; 31 страница аудио-отчета и 2 страницы GuitarSet визуально просмотрены, текст от 11 пт. Новый GPU-эксперимент dev_lr0003_seed42_20261014-2338 запущен, baseline обучается; свежие seed42 веса, lr=0.0003, batch256, FP32, пять эпох на модель. Автоматический аудит/сравнительный PDF ожидаются после очереди; запуск не объявляется завершением. Test и обучение GuitarSet не запускались, старые результаты и сторонние изменения сохранены.

- 2026-10-15T00:01:37+05:00: LR trial dev_lr0003_seed42_20261014-2338: TabCNNBaseline epoch 1/5, Val F1=0.3911.

- 2026-10-15T00:02:29+05:00: Research preparation research_20261015_v2 completed; CPU-only protocol/specs/catalog; GPU training untouched.

- 2026-10-15T00:03:49+05:00: Research preparation research_20261015_v3 completed; CPU-only protocol/specs/catalog; GPU training untouched.

- 2026-10-15T00:06:37+05:00: Research preparation research_20261015_v4 completed; CPU-only protocol/specs/catalog; GPU training untouched.

- 2026-10-15T00:07:24+05:00: Research preparation research_20261015_v4 completed; CPU-only protocol/specs/catalog; GPU training untouched.

- 2026-10-15T00:08:38+05:00: Параллельная CPU-подготовка research_20261015_v4 завершена: три процесса и общий PDF за 23,31 с; повтор за 12,50 с переиспользовал три проверенных результата. Девять целевых CPU-тестов очереди/панели прошли; CUDA-тесты не запускались. GuitarSet: 357 записей, 30 заданий, шесть исполнителей, точных дублей файлов/PCM/note_midi нет; предложены внешний перенос и шестикратный performer holdout, splits не назначены. Спецификации 1D U-Net++/LinkNet, 330 лабораторных артефактов и 15 аудио; PDF 6 страниц, текст от 11 пт, страницы/схемы просмотрены. SHA-256 защищенных данных, исходников и старых checkpoint совпали. Добавлены research_prepare CLI/launcher и русские названия/RAM в панели. truststore 0.10.5 установлен из PyPI для системной проверки TLS без отключения верификации; первый неуспешный запуск и прошлые ревизии сохранены. Текущий Dev LR=0.0003 продолжает CUDA-обучение, новые модели/оценка/Test не запускались.

- 2026-10-15T00:24:43+05:00: LR trial dev_lr0003_seed42_20261014-2338: TabCNNBaseline epoch 2/5, Val F1=0.3908.

- 2026-10-15T00:28:42+05:00: По поручению Лизы выбран и поставлен следующий однофакторный опыт: Adam weight_decay=0.0001 при lr=0.0003; четыре прежние модели, свежие совпадающие seed42 веса, пять эпох, batch256 FP32. dev_wd0001_seed42_20261015-night, отдельный config/runner/report/CLI/launcher, PID2140 сейчас waiting. Старт только после успешного dev_lr0003_seed42_20261014-2338 и отчета, затем стандартная эксклюзивная GPU-блокировка. Ошибка/остановка/потеря предшественника запрещает старт; код/manifest/packed/конфигурация закреплены до ожидания. Два CPU-приемочных теста прошли за 79,523 с, включая точное восстановление всех четырех моделей, BN/optimizer/history, completed-budget no-op, изменение WD/initial weights и GPU mutual exclusion; три теста панели тоже прошли. Текущий LR source/next_stage_report/workflow_lock SHA совпали. Новый опыт еще не обучается, в его папке только queued.json; Test/GuitarSet не используются. Ориентир нового опыта 8–10 часов после нынешнего; Лиза вернется 15 октября к19:00, это не автоматический обрыв. После очереди авто аудит best/last и сравнительный PDF с11пт, визуальная проверка будущего PDF остается открытой. Монитор отдельный, секундный heartbeat; обновлен UI очереди и инструкция остановки только этой задачи.

- 2026-10-15T00:47:12+05:00: LR trial dev_lr0003_seed42_20261014-2338: TabCNNBaseline epoch 3/5, Val F1=0.3841.

- 2026-10-15T01:09:14+05:00: LR trial dev_lr0003_seed42_20261014-2338: TabCNNBaseline epoch 4/5, Val F1=0.3904.

- 2026-10-15T01:30:37+05:00: LR trial dev_lr0003_seed42_20261014-2338: TabCNNBaseline epoch 5/5, Val F1=0.3881.

- 2026-10-15T01:52:38+05:00: LR trial dev_lr0003_seed42_20261014-2338: FullFrequencyUNet epoch 1/5, Val F1=0.3952.

- 2026-10-15T02:14:48+05:00: LR trial dev_lr0003_seed42_20261014-2338: FullFrequencyUNet epoch 2/5, Val F1=0.3877.

- 2026-10-15T02:37:08+05:00: LR trial dev_lr0003_seed42_20261014-2338: FullFrequencyUNet epoch 3/5, Val F1=0.3761.

- 2026-10-15T02:59:01+05:00: LR trial dev_lr0003_seed42_20261014-2338: FullFrequencyUNet epoch 4/5, Val F1=0.3806.

- 2026-10-15T03:20:56+05:00: LR trial dev_lr0003_seed42_20261014-2338: FullFrequencyUNet epoch 5/5, Val F1=0.3833.

- 2026-10-15T03:42:21+05:00: LR trial dev_lr0003_seed42_20261014-2338: TruncatedFrequencyUNet epoch 1/5, Val F1=0.4171.

- 2026-10-15T04:03:40+05:00: LR trial dev_lr0003_seed42_20261014-2338: TruncatedFrequencyUNet epoch 2/5, Val F1=0.3995.

- 2026-10-15T04:24:57+05:00: LR trial dev_lr0003_seed42_20261014-2338: TruncatedFrequencyUNet epoch 3/5, Val F1=0.3857.

- 2026-10-15T04:46:18+05:00: LR trial dev_lr0003_seed42_20261014-2338: TruncatedFrequencyUNet epoch 4/5, Val F1=0.3932.

- 2026-10-15T05:07:41+05:00: LR trial dev_lr0003_seed42_20261014-2338: TruncatedFrequencyUNet epoch 5/5, Val F1=0.3947.

- 2026-10-15T05:28:49+05:00: LR trial dev_lr0003_seed42_20261014-2338: AdditiveFrequencyEncoder epoch 1/5, Val F1=0.3925.

- 2026-10-15T05:50:01+05:00: LR trial dev_lr0003_seed42_20261014-2338: AdditiveFrequencyEncoder epoch 2/5, Val F1=0.3911.

- 2026-10-15T06:11:12+05:00: LR trial dev_lr0003_seed42_20261014-2338: AdditiveFrequencyEncoder epoch 3/5, Val F1=0.3849.

- 2026-10-15T06:32:22+05:00: LR trial dev_lr0003_seed42_20261014-2338: AdditiveFrequencyEncoder epoch 4/5, Val F1=0.3945.

- 2026-10-15T07:58:15+05:00: После обращения Лизы восстановлены процессы без смены experiment_id и без сброса весов. System Event1074: TrustedInstaller инициировал плановую перезагрузку для обновления Windows в06:39; журнал также содержит перезапуск06:37. Старые процессы отсутствовали, это не просто сон. Читаемые last_checkpoint: baseline/Full/Truncated epoch5 next_batch0 global_step30715; Additive epoch4 next_batch0 global_step24572. Регуляризация еще не начиналась (только queued.json), закрепленный код совпал. Возобновлен dev_lr0003_seed42_20261014-2338, новый PID25896; три завершенные модели пропущены без optimizer steps, Additive реально продолжает пятую эпоху на CUDA (batch198 и растет). Вновь запущена зависимая очередь dev_wd0001_seed42_20261015-night, PID11484 waiting до полного LR-отчета. Панель8765 запущена и открыта. Неподтвержденные checkpoint шаги пятой эпохи пересчитываются штатно; Test/данные/конфигурации не менялись. Настройки Windows Update и питания не изменялись.

- 2026-10-15T08:19:50+05:00: LR trial dev_lr0003_seed42_20261014-2338: AdditiveFrequencyEncoder epoch 5/5, Val F1=0.3875.

- 2026-10-15T08:21:24+05:00: LR trial dev_lr0003_seed42_20261014-2338 completed: four models, five epochs, CPU audit/report; no Test or GuitarSet evaluation.

- 2026-10-15T08:43:07+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TabCNNBaseline epoch 1/5, Val F1=0.3921.

- 2026-10-15T09:04:27+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TabCNNBaseline epoch 2/5, Val F1=0.3944.

- 2026-10-15T09:25:23+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TabCNNBaseline epoch 3/5, Val F1=0.3884.

- 2026-10-15T09:46:18+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TabCNNBaseline epoch 4/5, Val F1=0.3990.

- 2026-10-15T10:07:12+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TabCNNBaseline epoch 5/5, Val F1=0.3949.

- 2026-10-15T10:28:53+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: FullFrequencyUNet epoch 1/5, Val F1=0.3981.

- 2026-10-15T10:50:39+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: FullFrequencyUNet epoch 2/5, Val F1=0.3875.

- 2026-10-15T11:12:19+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: FullFrequencyUNet epoch 3/5, Val F1=0.3837.

- 2026-10-15T11:33:59+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: FullFrequencyUNet epoch 4/5, Val F1=0.3890.

- 2026-10-15T11:55:44+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: FullFrequencyUNet epoch 5/5, Val F1=0.3830.

- 2026-10-15T12:16:47+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TruncatedFrequencyUNet epoch 1/5, Val F1=0.4147.

- 2026-10-15T12:37:45+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TruncatedFrequencyUNet epoch 2/5, Val F1=0.4035.

- 2026-10-15T12:58:57+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TruncatedFrequencyUNet epoch 3/5, Val F1=0.3834.

- 2026-10-15T13:20:08+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TruncatedFrequencyUNet epoch 4/5, Val F1=0.3942.

- 2026-10-15T13:41:12+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: TruncatedFrequencyUNet epoch 5/5, Val F1=0.3997.

- 2026-10-15T14:02:09+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: AdditiveFrequencyEncoder epoch 1/5, Val F1=0.3920.

- 2026-10-15T14:23:08+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: AdditiveFrequencyEncoder epoch 2/5, Val F1=0.3890.

- 2026-10-15T14:44:04+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: AdditiveFrequencyEncoder epoch 3/5, Val F1=0.3866.

- 2026-10-15T15:04:57+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: AdditiveFrequencyEncoder epoch 4/5, Val F1=0.4010.

- 2026-10-15T15:25:54+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night: AdditiveFrequencyEncoder epoch 5/5, Val F1=0.3973.

- 2026-10-15T15:27:25+05:00: Weight-decay trial dev_wd0001_seed42_20261015-night completed: four models, five epochs, CPU audit/report; no Test or GuitarSet evaluation.

- 2026-10-15T19:23:29+05:00: Вечерний аудит завершенных Dev-опытов: исходный LR=.001, LR=.0003 и LR=.0003+WD=.0001; все 12 запусков имеют5 эпох, новые очереди завершились08:21 и15:27 соответственно. Повторный CPU-аудит проверил24 best/last checkpoint, конечные веса/Adam, last global_step30715, одинаковые Train/Val signatures, свежие совпадающие initial weights двух новых опытов, текущие file identities/manifest/packed/code hashes и неизменность reference checkpoint. Метрики пересчитаны из сохраненных confusion matrices, совпали; нового inference/Test/GuitarSet evaluation нет. Первый проход сводки исправлен для старого JSON wrapper metrics; успешный запуск audit завершился без изменений обученных весов. Лучший Val F1=.417057 у Truncated LR=.0003 безWD; WD best=.414665, last=.399729. Девять из12 best на первой эпохе; один seed не доказывает устойчивый рейтинг. Краткий Valya_Dev_Summary.pdf:2 страницы, от11пт, фактические кривые, визуально проверен; оба подробных9-страничных PDF тоже просмотрены. Результаты в reports/dev_controls_20261015, источники audit.json/image_index.json, SUMMARY.md; план обновлен. Новых обучений не запущено.

- 2026-10-15T19:44:53+05:00: GuitarSet external evaluation guitarset_external_20261015 completed: eight frozen variants, 357 tracks; no training or SynthTab Test. PDF visual review pending.

- 2026-10-15T19:50:00+05:00: Внешняя оценка GuitarSet завершена и проверена: 8 вариантов x 680553 кадра, 357 записей, CUDA FP32 batch256, 352,944 с. Best заранее выбраны по Dev Val; checkpoint и исходники неизменны, optimizer/Test не использовались. Active F1 LR/WD: baseline .3163/.3300, Full .3053/.3109, Truncated .2637/.2627, Additive .3072/.3161. Baseline WD CI95% [.2867;.3789], bootstrap1000 по 30 композиционным группам, один train seed. Четыре целевых CPU-теста прошли, полный suite повторно не запускался. Сохранены трековые receipts, метрики/группы/ошибки, аудио/PNG/активации и listen.html. Все 4 страницы REPORT.pdf от11пт визуально просмотрены, дефектов не найдено. README и постоянный план обновлены. GuitarSet теперь исследованный внешний набор, не нетронутый Test для дальнейшего подбора. Новые очереди не назначены.

- 2026-10-15T20:05:00+05:00: Реализованы 1D FrequencyUNetPlusPlus и FrequencyLinkNet по закреплённой спецификации; точные числа параметров2054620/2278204. Старые классы не изменены. Отдельная очередь dev_architecture_pilot: полный suite, проверка Dev/packed/прежней выборки, два однопроходных пилота LR=.0003 WD0 FP32 seed42, stop/resume первого шага и завершённого бюджета, PDF/PNG и прогноз. Целевые5 CPU/CUDA-тестов прошли за11,073с. Монитор открыт. План/README дополнены; основное обучение и Test в очередь не входят.

- 2026-10-15T20:15:05+05:00: Architecture pilots architectures_20261015: U-Net++ and LinkNet completed one Dev pass at batch 256; no main training or Test. PDF awaits visual review.

- 2026-10-15T20:17:30+05:00: Пилоты полностью проверены. Полный suite:125 тестов за355,631с, без ошибок; сверка40960 исходных/packed примеров точная. CUDA FP32 batch256,32768 Train/8192 Val, Adam LR=.0003 WD0, по128 шагов. U-Net++ F1=.435026,822.7 кадров/с,633МиБ VRAM; LinkNet F1=.412417,851.0 кадров/с,452МиБ VRAM. Оба stop/resume и completed-budget restore успешны; OOM не было. Последующий read-only CPU-аудит сверил checkpoint/истории/128 шаговых loss и F1; синтетический экспорт подтвердил неизменность RNG/BN/режимов/весов. Все6 страниц PDF от11пт визуально проверены. Предварительные5 эпох полного Dev: U-Net++2.65ч Train+.08ч Val, LinkNet2.57ч+.05ч, без checkpoint/init/экспорта, не гарантированный срок. Сама очередь с тестами/сверкой589.742с. Старые результаты сохранены, Test/GuitarSet и основное обучение не запускались; очередь завершена. План и README обновлены, артефакты dev/architecture_pilots/architectures_20261015.

### Временные CPU-Тесты Нового Runner

Следующие строки с guitar-iteration0-564cum6x относятся только к синтетической
CPU-fixture, не к реальному Dev-обучению. Перенаправление тестовых событий
исправлено, последующие тесты не пишут эпохи в проектный журнал.

- 2026-10-15T20:41:30+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 1/5, Val F1=0.6667.

- 2026-10-15T20:41:31+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 2/5, Val F1=0.6667.

- 2026-10-15T20:41:34+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 3/5, Val F1=0.6667.

- 2026-10-15T20:41:36+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 4/5, Val F1=0.6667.

- 2026-10-15T20:41:37+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 5/5, Val F1=0.7273.

- 2026-10-15T20:41:38+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 1/5, Val F1=0.6667.

- 2026-10-15T20:41:39+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 2/5, Val F1=0.6667.

- 2026-10-15T20:41:40+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 3/5, Val F1=0.6667.

- 2026-10-15T20:41:41+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 4/5, Val F1=0.6667.

- 2026-10-15T20:41:42+05:00: LR trial guitar-iteration0-564cum6x: FrequencyUNetPlusPlus epoch 5/5, Val F1=0.7273.

- 2026-10-15T20:41:45+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 1/5, Val F1=0.6667.

- 2026-10-15T20:41:46+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 2/5, Val F1=0.6667.

- 2026-10-15T20:41:47+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 3/5, Val F1=0.6667.

- 2026-10-15T20:41:48+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 4/5, Val F1=0.6667.

- 2026-10-15T20:41:49+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 5/5, Val F1=0.6667.

- 2026-10-15T20:41:50+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 1/5, Val F1=0.6667.

- 2026-10-15T20:41:52+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 2/5, Val F1=0.6667.

- 2026-10-15T20:41:53+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 3/5, Val F1=0.6667.

- 2026-10-15T20:41:54+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 4/5, Val F1=0.6667.

- 2026-10-15T20:41:55+05:00: LR trial guitar-iteration0-564cum6x: FrequencyLinkNet epoch 5/5, Val F1=0.6667.

### Основная Очередь Новых Архитектур

- 2026-10-15T20:47:57+05:00: Подготовлены отдельные dev_architecture_train, architecture_external и architecture_training_report; launcher ведёт в новый CLI, закреплённые модули пилота/старые runner не изменены. Допуск проверяет CORE hashes, пилотные selections/checkpoint и audit, Adam/LR/WD и прежние результаты. Свежие initial_weights.pt фиксируются до обучения. Очередь: full suite, два5-эпохных Dev-обучения LR=.0003 WD0 seed42 batch256 FP32, CPU-аудит, best/last Dev Val, два best на GuitarSet, шестимодельный PDF. Порог checkpoint1000/300с, резерв100ГиБ, RAM6ГиБ, эксклюзивная GPU-блокировка, Windows execution request без изменения power plan. Целевые тесты5 эпох/resume и PDF прошли; ошибка mock в дополнительном тесте очереди исправлена. Реальное обучение пока не запущено. README и план обновлены.

- 2026-10-15T20:58:27+05:00: Реальная очередь dev_architectures_lr0003_seed42_20261015 запущена, PID2804. Окончательные130 тестов прошли за354.672с. Предыдущая подготовительная попытка штатно остановлена до GPU-обучения, затем усилены hash-проверки checkpoint после CPU-аудита и сверка GuitarSet manifest с прежним external identity; это отражено в сохранённых журналах, не является текущей ошибкой. Admission/CORE hashes/выборки/пилотные checkpoint/audit/Dev-packed прошли. U-Net++ реально обучается с20:57:50, epoch1, batch118 на момент снимка; LR=.0003 WD0 FP32 batch256, RAM1.30ГиБ, Torch VRAM633МиБ, ошибка null. Initial_weights.pt, initialization.json, checkpoint step0 и фактический step_loss.jsonl созданы. Следом автоматически LinkNet, CPU-аудит, best/last Dev Val, два best GuitarSet и сравнение6 архитектур; до их завершения готовность не объявлять. Автоматизация u-net-linknet проверяет завершение/ошибку и все страницы PDF, после проверки обновляет документы и приостанавливается; штатная локальная очередь автономна. Новые seed/Full/SynthTab Test не запускаются. Код после успешного suite не менялся.

- 2026-10-15T21:03:39+05:00: Первый реальный периодический checkpoint U-Net++ (step1000,epoch0,next_batch1000,epoch_samples256000) прочитан на CPU без CUDA/inference/optimizer steps. Проверены конечный loss, train/val signatures, непустой Adam state со step1000 и изменение heads.0.weight относительно закреплённых свежих весов. first_checkpoint_check.json сохранён, отдельный монитор завершён. Основная очередь продолжает epoch1, PID2804/error null, прогноз около5ч плюс постобработка; текущая скорость около1000 кадров/с. Монитор открыт, снимок monitor_training_start.jpg сохранён. Не объявлять пятиэпохное обучение и итоговый PDF завершёнными до фактического завершения цепочки.

- 2026-10-15T21:50:06+05:00: По прямому разрешению Лизы обновлена существующая heartbeat-автоматизация u-net-linknet: теперь после аудита/анализа завершённого опыта записывает результаты и самостоятельно выбирает, тестирует и запускает следующий обоснованный эксперимент до итогового сравнения/отчёта. Интервал30мин сохранён, имя «Люма: эксперименты GuitarTabs до итогового отчёта». Прежнее правило остановиться после текущего отчёта отменено этим новым разрешением. Приоритет - проверка устойчивости по Dev на новых seed, одинаковые условия и явные гипотезы; без бесконечного поиска и подбора по GuitarSet/Test. Сохранены монитор/блокировка/резерв/лимитRAM/детерминированность и защита данных. Деньги, публикация, push и удаления не разрешены. Текущая очередь PID2804 жива, error null; её код и настройки не менялись. TRAINING_PLAN.md дополнен новым разрешением. Достаточность оставшегося лимита не гарантируется.

- 2026-10-15T21:25:28+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyUNetPlusPlus epoch 1/5, Val F1=0.3930.

- 2026-10-15T21:52:56+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyUNetPlusPlus epoch 2/5, Val F1=0.3813.

- 2026-10-15T22:19:39+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyUNetPlusPlus epoch 3/5, Val F1=0.3801.

- 2026-10-15T22:46:04+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyUNetPlusPlus epoch 4/5, Val F1=0.3875.

- 2026-10-15T23:12:35+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyUNetPlusPlus epoch 5/5, Val F1=0.3906.

- 2026-10-15T23:38:10+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyLinkNet epoch 1/5, Val F1=0.3945.

- 2026-10-16T00:03:43+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyLinkNet epoch 2/5, Val F1=0.3805.

- 2026-10-16T00:19:24+05:00: По просьбе Лизы обновлён prompt существующей автоматизации u-net-linknet: режим экономии последних17% отменён после восстановления пятичасового лимита; интервал30мин сохранён. Полноценные анализ/реализация/тесты/визуальная проверка имеют приоритет над искусственной краткостью. Разрешена независимая CPU-подготовка без изменения закреплённого текущим обучением кода/данных и без конкуренции за GPU, с монитором и прежними ресурсными ограничениями. Остальные научные, финансовые и технические защиты сохранены. План обновлён; постоянная доступность лимита не гарантируется.

- 2026-10-16T00:29:29+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyLinkNet epoch 3/5, Val F1=0.3692.

- 2026-10-16T00:55:10+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyLinkNet epoch 4/5, Val F1=0.3737.

- 2026-10-16T01:20:48+05:00: LR trial dev_architectures_lr0003_seed42_20261015: FrequencyLinkNet epoch 5/5, Val F1=0.3632.

- 2026-10-16T01:25:58+05:00: Architecture training dev_architectures_lr0003_seed42_20261015 complete: two fresh models x five epochs, CPU audit, Dev Val and GuitarSet, report. PDF visual review pending; no SynthTab Test or further training.

- 2026-10-16T01:50:00+05:00: Проверены complete отчёта, CPU audit (обе модели30715 шагов), отдельная GuitarSet-оценка и ВСЕ6 PNG страниц PDF; pdf_checks отмечен после просмотра, minimum_text_pt11. Best Dev U-Net++0.3930, LinkNet0.3945; best epoch1 у обеих. Train loss падает, Val loss растёт; увеличение эпох не обосновано. Зарегистрировано сравнение всех6 архитектур на seed43/44 при прежних LR=.0003 WD0/5epochs/batch256FP32. Новый отдельный runner без изменения прежних pinned-модулей; Test/GuitarSet в репликациях закрыты. Реальный запуск только после тестов; подготовка не считается запуском.

- 2026-10-16T02:00:00+05:00: Созданы dev_seed_replicates.py, tests/test_seed_replicates.py и отдельная ветка launcher. CPU-тесты seed43/44 подтвердили точное восстановление весов/BN/Adam/history/RNG посреди эпохи и отсутствие повторных steps завершённого бюджета. Полный monitored suite132 теста/334.484с прошёл. Очередь dev_seeds43_44_20261016 реально работает на CUDA, Python PID28888; baseline seed43 checkpoint step1000/next_batch1000 CPU-прочитан, seed43, Adam state и конечность проверены (first_checkpoint_check.json). RAM около1.93ГиБ, peakVRAM0.33ГиБ, свободно около275ГиБ. Оценка12 запусков23–26ч без гарантии. Автоматизация u-net-linknet переключена на новый parent monitor; прежние модули/данные/checkpoint не правились. Все12 запусков пока НЕ завершены; последующий общий анализ seed42/43/44 обязателен. Test/GuitarSet в новой очереди не используются.

- 2026-10-16T02:17:00+05:00: Heartbeat подтвердил здоровую очередь seed43/44: PID28888 жив, секундный heartbeat, прогресс1532160 кадров, ошибок нет. Обнаружена порча кириллицы сохранённого prompt при предыдущем чтении через терминал; prompt восстановлен напрямую через automation_update, актуальная очередь/монитор и все исследовательские ограничения закреплены. Повторное чтение TOML с ensure_ascii=True подтвердило корректную кириллицу, отсутствие U+FFFD и ссылку на dev_seeds43_44_20261016. Код/данные/config активного обучения не менялись.

- 2026-10-16T02:17:27+05:00: Seed replication 43: TabCNNBaseline epoch 1/5, Val F1=0.3894.

- 2026-10-16T02:38:43+05:00: Seed replication 43: TabCNNBaseline epoch 2/5, Val F1=0.3901.

- 2026-10-16T03:00:00+05:00: Seed replication 43: TabCNNBaseline epoch 3/5, Val F1=0.4012.

- 2026-10-16T03:21:20+05:00: Seed replication 43: TabCNNBaseline epoch 4/5, Val F1=0.4014.

- 2026-10-16T03:42:47+05:00: Seed replication 43: TabCNNBaseline epoch 5/5, Val F1=0.3970.

- 2026-10-16T04:05:07+05:00: Seed replication 43: FullFrequencyUNet epoch 1/5, Val F1=0.3981.

- 2026-10-16T04:27:19+05:00: Seed replication 43: FullFrequencyUNet epoch 2/5, Val F1=0.3920.

- 2026-10-16T04:49:15+05:00: Seed replication 43: FullFrequencyUNet epoch 3/5, Val F1=0.3915.

- 2026-10-16T05:11:00+05:00: Seed replication 43: FullFrequencyUNet epoch 4/5, Val F1=0.3923.

- 2026-10-16T05:32:44+05:00: Seed replication 43: FullFrequencyUNet epoch 5/5, Val F1=0.3803.

- 2026-10-16T05:53:55+05:00: Seed replication 43: TruncatedFrequencyUNet epoch 1/5, Val F1=0.3916.

- 2026-10-16T06:15:06+05:00: Seed replication 43: TruncatedFrequencyUNet epoch 2/5, Val F1=0.3900.

- 2026-10-16T06:36:12+05:00: Seed replication 43: TruncatedFrequencyUNet epoch 3/5, Val F1=0.3797.

- 2026-10-16T06:57:27+05:00: Seed replication 43: TruncatedFrequencyUNet epoch 4/5, Val F1=0.3879.

- 2026-10-16T07:18:31+05:00: Seed replication 43: TruncatedFrequencyUNet epoch 5/5, Val F1=0.3824.

- 2026-10-16T07:39:30+05:00: Seed replication 43: AdditiveFrequencyEncoder epoch 1/5, Val F1=0.3738.

- 2026-10-16T08:00:00+05:00: По просьбе Лизы параллельно подготовлен отдельный краткий отчёт для Вали по последнему завершённому seed42-опыту U-Net++/LinkNet и сравнению шести архитектур. Каталог reports/valya_architectures_20261016: PDF3 страницы (текст от11пт), Markdown, график фактических кривых, SHA-256 источников sources.json, PNG всех страниц. Все3 страницы визуально просмотрены, pdf_checks отмечен. CPU-задача имела отдельный монитор; исходные результаты сверены по SHA без изменений. Первая сборка остановилась из-за отсутствующей Windows tzdata; только отдельный report-скрипт исправлен на явный UTC+05:00, повтор завершён. Очередь seed43/44, её код/config и обучение не менялись; частичные результаты не включены в завершённое сравнение.

- 2026-10-16T08:00:54+05:00: Seed replication 43: AdditiveFrequencyEncoder epoch 2/5, Val F1=0.3802.

- 2026-10-16T08:23:19+05:00: Seed replication 43: AdditiveFrequencyEncoder epoch 3/5, Val F1=0.3867.

- 2026-10-16T08:45:28+05:00: Seed replication 43: AdditiveFrequencyEncoder epoch 4/5, Val F1=0.3785.

- 2026-10-16T09:06:26+05:00: Seed replication 43: AdditiveFrequencyEncoder epoch 5/5, Val F1=0.3735.

- 2026-10-16T09:32:47+05:00: Seed replication 43: FrequencyUNetPlusPlus epoch 1/5, Val F1=0.3932.

- 2026-10-16T09:59:08+05:00: Seed replication 43: FrequencyUNetPlusPlus epoch 2/5, Val F1=0.3784.

- 2026-10-16T10:25:23+05:00: Seed replication 43: FrequencyUNetPlusPlus epoch 3/5, Val F1=0.3721.

- 2026-10-16T10:51:37+05:00: Seed replication 43: FrequencyUNetPlusPlus epoch 4/5, Val F1=0.3674.

- 2026-10-16T11:17:54+05:00: Seed replication 43: FrequencyUNetPlusPlus epoch 5/5, Val F1=0.3744.

- 2026-10-16T11:43:27+05:00: Seed replication 43: FrequencyLinkNet epoch 1/5, Val F1=0.3922.

- 2026-10-16T12:08:58+05:00: Seed replication 43: FrequencyLinkNet epoch 2/5, Val F1=0.3851.

- 2026-10-16T12:34:26+05:00: Seed replication 43: FrequencyLinkNet epoch 3/5, Val F1=0.3952.

- 2026-10-16T12:59:54+05:00: Seed replication 43: FrequencyLinkNet epoch 4/5, Val F1=0.3829.

- 2026-10-16T13:25:25+05:00: Seed replication 43: FrequencyLinkNet epoch 5/5, Val F1=0.3798.

- 2026-10-16T13:46:27+05:00: Seed replication 44: TabCNNBaseline epoch 1/5, Val F1=0.3897.

- 2026-10-16T14:07:27+05:00: Seed replication 44: TabCNNBaseline epoch 2/5, Val F1=0.3958.

- 2026-10-16T14:28:28+05:00: Seed replication 44: TabCNNBaseline epoch 3/5, Val F1=0.3980.

- 2026-10-16T14:49:27+05:00: Seed replication 44: TabCNNBaseline epoch 4/5, Val F1=0.3939.

- 2026-10-16T15:10:25+05:00: Seed replication 44: TabCNNBaseline epoch 5/5, Val F1=0.3967.

- 2026-10-16T15:32:10+05:00: Seed replication 44: FullFrequencyUNet epoch 1/5, Val F1=0.3714.

- 2026-10-16T15:53:54+05:00: Seed replication 44: FullFrequencyUNet epoch 2/5, Val F1=0.3774.

- 2026-10-16T16:15:46+05:00: Seed replication 44: FullFrequencyUNet epoch 3/5, Val F1=0.3722.

- 2026-10-16T16:37:36+05:00: Seed replication 44: FullFrequencyUNet epoch 4/5, Val F1=0.3607.

- 2026-10-16T16:59:20+05:00: Seed replication 44: FullFrequencyUNet epoch 5/5, Val F1=0.3682.

- 2026-10-16T17:20:32+05:00: Seed replication 44: TruncatedFrequencyUNet epoch 1/5, Val F1=0.4148.

- 2026-10-16T17:41:43+05:00: Seed replication 44: TruncatedFrequencyUNet epoch 2/5, Val F1=0.3993.

- 2026-10-16T18:02:55+05:00: Seed replication 44: TruncatedFrequencyUNet epoch 3/5, Val F1=0.4059.

- 2026-10-16T18:24:01+05:00: Seed replication 44: TruncatedFrequencyUNet epoch 4/5, Val F1=0.3888.

- 2026-10-16T18:45:25+05:00: Seed replication 44: TruncatedFrequencyUNet epoch 5/5, Val F1=0.3877.

- 2026-10-16T18:53:00+05:00: По просьбе Лизы подготовлен СВЕЖИЙ промежуточный отчёт для Вали, reports/valya_progress_20261016_1851/REPORT.pdf (срез18:52:18). Включены9 завершённых запусков seed43/44 и6 seed42; оставшиеся3 seed44 явно не завершены. Сохранены snapshot.json, SHA-256 источников, Markdown,2 графика,3 PNG страниц; все страницы визуально проверены, текст11пт. Сравнение42/43 полное для шести моделей, общего среднего по неодинаковым наборам seed нет. CPU-экспорт отдельным монитором, активная CUDA-очередь/код/config не менялись.

- 2026-10-16T19:17:27+05:00: По явной просьбе Лизы обучение штатно остановлено для игры через --stop. Parent state=stopped, PID28888 завершился; автоматизация u-net-linknet переведена в PAUSED с сохранением prompt/интервала. Last checkpoint seed44/AdditiveFrequencyEncoder CPU-прочитан: epoch1 (одна полная эпоха), next_batch2215 во второй эпохе, global_step8358, seed44; Adam state сохранён, веса конечны. Готовы9/12 запусков, после остатка Additive остаются U-Net++/LinkNet seed44. Точка и команда resume прежнего experiment_id записаны в TRAINING_PLAN.md. До явного возобновления Лизой ничего не запускать.

- 2026-10-16T19:09:17+05:00: Seed replication 44: AdditiveFrequencyEncoder epoch 1/5, Val F1=0.3856.

- 2026-10-18T12:56:28+05:00: Лиза явно попросила продолжить. Перед стартом подтверждены отсутствие Python-обучений, неизменность закреплённого кода, checkpoint Additive seed44 step8358/epoch1/next_batch2215, свободно274.6ГиБ. Прежняя очередь dev_seeds43_44_20261016 возобновлена через launcher, Python PID21272; девять завершённых моделей не переобучались. Панель8765 запущена и направлена в браузер; автоматизация u-net-linknet ACTIVE, интервал30мин и prompt сохранены с явной записью разрешения18 октября. Реальное CUDA-продолжение подтверждено прогрессом и новым CPU-прочитанным checkpoint step9358/next_batch3215, seed44, Adam state. Код/данные/config не правились; далее остаток Additive и U-Net++/LinkNet seed44, затем анализ.

- 2026-10-18T13:08:12+05:00: Seed replication 44: AdditiveFrequencyEncoder epoch 2/5, Val F1=0.4001.

- 2026-10-18T14:05:10+05:00: Seed replication 44: AdditiveFrequencyEncoder epoch 3/5, Val F1=0.3820.

- 2026-10-18T14:33:03+05:00: Seed replication 44: AdditiveFrequencyEncoder epoch 4/5, Val F1=0.3794.

- 2026-10-18T15:01:01+05:00: Seed replication 44: AdditiveFrequencyEncoder epoch 5/5, Val F1=0.3813.

- 2026-10-18T15:42:06+05:00: Seed replication 44: FrequencyUNetPlusPlus epoch 1/5, Val F1=0.3817.

- 2026-10-18T16:09:34+05:00: Seed replication 44: FrequencyUNetPlusPlus epoch 2/5, Val F1=0.3891.

- 2026-10-18T16:36:32+05:00: Seed replication 44: FrequencyUNetPlusPlus epoch 3/5, Val F1=0.3815.

- 2026-10-18T17:03:20+05:00: Seed replication 44: FrequencyUNetPlusPlus epoch 4/5, Val F1=0.3833.

- 2026-10-18T17:30:43+05:00: Seed replication 44: FrequencyUNetPlusPlus epoch 5/5, Val F1=0.3880.

- 2026-10-18T17:57:00+05:00: Seed replication 44: FrequencyLinkNet epoch 1/5, Val F1=0.3879.

- 2026-10-18T18:23:16+05:00: Seed replication 44: FrequencyLinkNet epoch 2/5, Val F1=0.3883.

- 2026-10-18T18:49:36+05:00: Seed replication 44: FrequencyLinkNet epoch 3/5, Val F1=0.3873.

- 2026-10-18T19:15:38+05:00: Seed replication 44: FrequencyLinkNet epoch 4/5, Val F1=0.3742.

- 2026-10-18T19:40:59+05:00: Seed replication 44: FrequencyLinkNet epoch 5/5, Val F1=0.3754.

- 2026-10-18T19:41:00+05:00: Replication dev_seeds43_44_20261016 complete: six architectures x seeds43/44, five epochs; analysis pending.

- 2026-10-18T19:54:00+05:00: Очередь12 повторов завершена без ошибок; отдельная monitored CPU-задача reports/matched_seeds_20261018 проверила все36 best/last checkpoint18 опытов: epoch5/step30715 last, Adam/RNG/конечность/сигнатуры/initial weights новых seed/истории/step loss и графики, неизменность кода/исходников/packed-кэша. Аудит complete. Сохранены comparison.json с18 историями и SHA-256, audit.json, sources.json,2 PNG графика, Markdown и PDF5страниц. Все5 страниц визуально просмотрены, minimum_text_pt11, pdf_checks отмечен. Mean±sampleSD best Dev F1: Truncated0.4078±0.0141, baseline0.3968±0.0052, Additive0.3938±0.0068, LinkNet0.3926±0.0038, U-Net++0.3918±0.0023, Full0.3902±0.0112. Ранги зависят отseed;3seed не доказывают статистическое превосходство. Last ниже best18/18, first-epoch best9/18; новые обучения/продление не обоснованы. SynthTab Test закрыт; внешняя GuitarSet и пострунные результаты толькоseed42, отсутствие43/44 явно указано. Итог зарегистрированного Dev-сравнения готов; автоматизацию приостановить после отчёта, финальный Test остаётся отдельным этапом с заранее закреплённым протоколом.

- 2026-10-18T20:36:00+05:00: Лиза утвердила недельную очередь реального аудио с лимитом30чGPU. Добавлены weekly_real_audio.py/weekly_protocol.py/weekly_reporting.py, config и launcher-команды. train_model получил явный guitarset_performer_v1; defaultcomposition и прежний формат defaultcheckpoint сохранены. Протокол оставляет composition IDs, проверяет исполнителей/записи/дубли; частям разрешено пересечение композиций только явно для нового опыта. Целевые monitored CPU-тесты5/5 прошли4.009с: exactresume весовBNAdamhistoryRNG, completedno-op, первая остановка после сохранённого шага, состав folds, дубли, batchповторы, источникподмена, бюджетresume/suspend и pairedbootstrap. Полный suite и реальные inference ещё не завершены. План/предел/оценки записаны до открытия SynthTab Test; дальнейшие старые запреты запуска заменены этим явным новым планом.

- 2026-10-18T20:49:00+05:00: Недельная очередь real_audio_20261018 реально запущена через launcher, Python PID14468, с эксклюзивной блокировкой и30ч persistent budget. Полный suite137/137 прошёл344.478с. До открытия Test закреплены18 Dev-best SHA и глобальная регистрация dev/final_evaluations/registered.json. Финальная оценка всех18 на203763 SynthTab Test кадрах завершена, per-track receipts/ошибки/PNG/WAV и report.json complete; все4 PNG страниц PDF визуально просмотрены, text11pt, pdf_checks отмечен. По этим результатам SynthTab-модели/настройки больше не подбирать. Сейчас идёт реальный перенос12 seed43/44 на357 GuitarSet-записях, первый вариант имеет сохранённые receipts; основные GuitarSet-обучения ещё не начаты, ждут6 пилотов/прогноза≤27ч. Автоматизация u-net-linknet ACTIVE обновлена на weekly monitor, интервал30мин,30члимит и бюджетный допуск сохранены. Старые результаты не перезаписаны.

- 2026-10-18T21:01:38+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch1, Val F1=0.6417.

- 2026-10-18T21:02:47+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch1, Val F1=0.6711.

- 2026-10-18T21:03:52+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch1, Val F1=0.3742.

- 2026-10-18T21:04:59+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch1, Val F1=0.6813.

- 2026-10-18T21:06:15+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch1, Val F1=0.6826.

- 2026-10-18T21:08:00+05:00: Heartbeat проверил завершение12 GuitarSet-transfer (каждый680553 кадров) и6 пилотов (32768Train/8192Val,128steps). Все3 страницы transferPDF и2 страницы pilotPDF визуально просмотрены,11пт, pdf_checks отмечены. После LinkNet-pilot сработал зарегистрированный бюджетный барьер: forecast37.703814ч +used0.506783ч превышает27ч допуска при лимите30ч/резерве3ч. Parentstate stopped, основных GuitarSet-обучений НОЛЬ, данных/моделей ошибки нет. Автоматизация u-net-linknet переведенаPAUSED, prompt/интервал сохранены. Лимит не увеличен, scope/epochs/batch не сокращены. Требуется решение Лизы: оставить паузу либо утвердить больший бюджет (45ч ориентир с резервом). Все старые Test/transfer receipts, checkpointпилотов и протокол сохранены; SynthTabTest не пересчитывать и не подгонять по нему.

- 2026-10-18T21:07:31+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch1, Val F1=0.6609.

- 2026-10-18T21:17:00+05:00: Лиза разрешила продолжить после предложения увеличить бюджет до45ч. Добавлен отдельный weekly_budget_extension.py без изменения pinned-кода исходной очереди/регистрации Test/настроек обучения. Продление регистрирует происхождение, SHA исходных identity/budget/готовых report и собственный код, переносит использованные1824.418с в новый gpu_budget_45h.json; старый бюджет30ч сохраняется. Порог допуска42ч с резервом3ч, прогноз37.7038ч. Целевые CPU-тесты3/3 проверили переносбезобнуления/resume, неизменность прежних receipts и отказ при подмене/сбросе,42чпорог. До реального main GPU-старта требуется полный suite. Старые Test/transfer/pilot inference повторно не запускать.

- 2026-10-18T21:20:04+05:00: Первый45ч worker прошёл полный suite140/140 за377.161с, затем остановился ДО main-training из-за AttributeError gs_manifest при read-only resume. Исходный закреплённый extension не редактировался. Добавлен weekly_extension_resume.py: отдельная подрегистрированная runtimev2-инициализация путей с собственным SHA, без изменения identity/Testreceipts/бюджета. Regression CPU-тест1/1 подтвердил восстановление путей, перенос учтённого времени и исходныеguards. Новый worker через runtimev2 запущен на полный suite; автоматизация обновлена на правильный entrypoint. Никакого main-training/checkpoint пока не объявлять до подтверждения реального шага.

- 2026-10-18T21:32:00+05:00: Runtimev2 прошёл полный suite141/141 за368.653с. Основное GuitarSet CV реально началось, worker PID22884, fold00/TabCNNBaseline CUDA. CPU-read last_checkpoint подтвердил global_step1000/next_batch1000, seed42, batch256, guitarset_performer_v1,24 optimizer states, RNG и конечные веса. Читаемость checkpoint проверена без изменения файла/обучения. Допуск45ч: forecast37.703814ч +used0.717504ч <42ч;3ч резерв сохранён. Уже завершённые18 SynthTabTest/12 transfer/6 пилотов переиспользованы без inference. Автоматизация ACTIVE, очередь36 основных обучений продолжается; пользовательская остановка сохраняет текущий батч.

- 2026-10-18T21:35:02+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch1, Val F1=0.6957.

- 2026-10-18T21:43:09+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch2, Val F1=0.7110.

- 2026-10-18T21:51:19+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch3, Val F1=0.7192.

- 2026-10-18T21:59:26+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch4, Val F1=0.7209.

- 2026-10-18T22:07:13+05:00: Weekly real_audio_20261018: fold00 TabCNNBaseline epoch5, Val F1=0.7265.

- 2026-10-18T22:12:00+05:00: Heartbeat: первое основное обучение1/36 complete, TabCNNBaseline/fold00. Read-only CPU audit last: epoch5/step8885/next_batch0/history5,24 состояния Adam, конечные веса, SHA совпал с result.json. Best=last, Val activeF1=.726533785 на эпохе5; фактический model_comparison.png визуально проверен (Train loss падает, Val loss растёт, ValF1 растёт). Это только Val одногоfold, не внешний Test/победитель. FullFrequencyUNet/fold00 уже обучается, PID22884 жив/heartbeat свежий, RAM1.65ГиБ, диск272ГиБ, бюджет1.49/45ч. Никаких изменений pinned-кода/данных/config и новых запусков; наружныеfolds закрыты до закрепления всех36best.

- 2026-10-18T22:15:22+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch1, Val F1=0.7432.

- 2026-10-18T22:23:33+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch2, Val F1=0.7278.

- 2026-10-18T22:31:36+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch3, Val F1=0.7300.

- 2026-10-18T22:39:40+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch4, Val F1=0.7298.

- 2026-10-18T22:48:04+05:00: Weekly real_audio_20261018: fold00 FullFrequencyUNet epoch5, Val F1=0.7409.

- 2026-10-18T22:56:30+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch1, Val F1=0.6423.

- 2026-10-18T23:04:49+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch2, Val F1=0.6458.

- 2026-10-18T23:12:44+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch3, Val F1=0.6823.

- 2026-10-18T23:13:00+05:00: Heartbeat audit2/36: FullFrequencyUNet/fold00 last epoch5/step8885/next_batch0/history5, best epoch1/step1777/ValF1=.743239166. Оба checkpoint прочитаны CPU:42 состояния Adam, конечные веса, SHA совпали с result.json; фактический график визуально проверен. Train loss снижается, Val loss растёт, лучший ValF1 на первой эпохе. Никаких изменений протокола/эпох и выводов об общем победителе. PID22884 жив, Truncated/fold00 epoch4, heartbeat свежий, RAM ниже6ГиБ, диск272ГиБ, budget2.49/45ч. Наружные Test не открывались.

- 2026-10-18T23:20:43+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch4, Val F1=0.6876.

- 2026-10-18T23:28:51+05:00: Weekly real_audio_20261018: fold00 TruncatedFrequencyUNet epoch5, Val F1=0.6910.

- 2026-10-18T23:36:57+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch1, Val F1=0.7343.

- 2026-10-18T23:42:00+05:00: Heartbeat audit3/36: TruncatedFrequencyUNet/fold00 last=best epoch5/step8885/next_batch0/history5, ValF1=.690958281. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold00 epoch2 продолжает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget2.99/45ч. ВнешниеfoldTest не открыты, изменения опыта не вносились. Уточнён план: отдельное расписание goat уже УДАЛЕНО по явной просьбе Лизы (не толькоPAUSED); GOAT остаётся исключительно будущим этапом.

- 2026-10-18T23:44:47+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch2, Val F1=0.7354.

- 2026-10-18T23:52:32+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch3, Val F1=0.7191.

- 2026-10-19T00:00:17+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch4, Val F1=0.7309.

- 2026-10-19T00:07:50+05:00: Weekly real_audio_20261018: fold00 AdditiveFrequencyEncoder epoch5, Val F1=0.7251.

- 2026-10-19T00:12:00+05:00: Heartbeat audit4/36: Additive/fold00 last epoch5/step8885/next_batch0/history5, best epoch2/step3554/ValF1=.735411052. Оба checkpoint CPU-прочитаны:28 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен (Train loss снижается, Val loss растёт, best ValF1 на эпохе2). U-Net++/fold00 epoch1 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget3.49/45ч. Никаких изменений pinned-файлов/опыта, наружныеfoldTest не открыты, GOAT не запускался.

- 2026-10-19T00:17:17+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch1, Val F1=0.7258.

- 2026-10-19T00:26:37+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch2, Val F1=0.7270.

- 2026-10-19T00:35:57+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch3, Val F1=0.7313.

- 2026-10-19T00:45:01+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch4, Val F1=0.7384.

- 2026-10-19T00:54:04+05:00: Weekly real_audio_20261018: fold00 FrequencyUNetPlusPlus epoch5, Val F1=0.7384.

- 2026-10-19T01:02:58+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch1, Val F1=0.7266.

- 2026-10-19T01:11:41+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch2, Val F1=0.7239.

- 2026-10-19T01:12:00+05:00: Heartbeat audit5/36: U-Net++/fold00 last epoch5/step8885/next_batch0/history5, best epoch4/step7108/ValF1=.738418137. Оба checkpoint CPU-прочитаны:104 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. LinkNet/fold00 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget4.49/45ч. Никаких изменений pinned-файлов/протокола, наружныеfoldTest не открывались, GOAT не запускался.

- 2026-10-19T01:20:25+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch3, Val F1=0.7275.

- 2026-10-19T01:29:08+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch4, Val F1=0.7313.

- 2026-10-19T01:37:50+05:00: Weekly real_audio_20261018: fold00 FrequencyLinkNet epoch5, Val F1=0.7277.

- 2026-10-19T01:42:00+05:00: Первый полный fold обучения завершён,6/36. LinkNet/fold00 last epoch5/step8885/next_batch0/history5, best epoch4/step7108/ValF1=.731260470. Оба checkpoint CPU-прочитаны:87 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Начался fold01 baseline, PID22884 жив, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget4.99/45ч. Все шесть графиков fold00 просмотрены, это только Val, не внешнийTest и не общий рейтинг. Scope/настройки/код/данные не менялись; GOAT не запускался.

- 2026-10-19T01:45:22+05:00: Weekly real_audio_20261018: fold01 TabCNNBaseline epoch1, Val F1=0.6828.

- 2026-10-19T01:52:44+05:00: Weekly real_audio_20261018: fold01 TabCNNBaseline epoch2, Val F1=0.6913.

- 2026-10-19T02:00:06+05:00: Weekly real_audio_20261018: fold01 TabCNNBaseline epoch3, Val F1=0.7004.

- 2026-10-19T02:07:28+05:00: Weekly real_audio_20261018: fold01 TabCNNBaseline epoch4, Val F1=0.7071.

- 2026-10-19T02:14:51+05:00: Weekly real_audio_20261018: fold01 TabCNNBaseline epoch5, Val F1=0.7152.

- 2026-10-19T02:22:34+05:00: Weekly real_audio_20261018: fold01 FullFrequencyUNet epoch1, Val F1=0.7184.

- 2026-10-19T02:30:10+05:00: Weekly real_audio_20261018: fold01 FullFrequencyUNet epoch2, Val F1=0.7204.

- 2026-10-19T02:37:46+05:00: Weekly real_audio_20261018: fold01 FullFrequencyUNet epoch3, Val F1=0.7215.

- 2026-10-19T02:44:00+05:00: Heartbeat audit7/36: baseline/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.715158319. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Full/fold01 epoch4 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget6.01/45ч. Шаг8830 соответствует1766 батчам/fold01, не прежнемуfold00. Scope/эпохи/код/данные не менялись, наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T02:45:22+05:00: Weekly real_audio_20261018: fold01 FullFrequencyUNet epoch4, Val F1=0.7173.

- 2026-10-19T02:52:54+05:00: Weekly real_audio_20261018: fold01 FullFrequencyUNet epoch5, Val F1=0.7336.

- 2026-10-19T03:00:28+05:00: Weekly real_audio_20261018: fold01 TruncatedFrequencyUNet epoch1, Val F1=0.5760.

- 2026-10-19T03:07:56+05:00: Weekly real_audio_20261018: fold01 TruncatedFrequencyUNet epoch2, Val F1=0.6251.

- 2026-10-19T03:12:00+05:00: Heartbeat audit8/36: Full/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.733594486. Оба checkpoint CPU-прочитаны:42 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Truncated/fold01 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget6.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T03:15:24+05:00: Weekly real_audio_20261018: fold01 TruncatedFrequencyUNet epoch3, Val F1=0.6449.

- 2026-10-19T03:22:52+05:00: Weekly real_audio_20261018: fold01 TruncatedFrequencyUNet epoch4, Val F1=0.5984.

- 2026-10-19T03:30:21+05:00: Weekly real_audio_20261018: fold01 TruncatedFrequencyUNet epoch5, Val F1=0.6603.

- 2026-10-19T03:37:42+05:00: Weekly real_audio_20261018: fold01 AdditiveFrequencyEncoder epoch1, Val F1=0.7101.

- 2026-10-19T03:42:00+05:00: Heartbeat audit9/36: Truncated/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.660272659. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold01 epoch2 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск272ГиБ, budget6.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T03:44:56+05:00: Weekly real_audio_20261018: fold01 AdditiveFrequencyEncoder epoch2, Val F1=0.7179.

- 2026-10-19T03:52:11+05:00: Weekly real_audio_20261018: fold01 AdditiveFrequencyEncoder epoch3, Val F1=0.7058.

- 2026-10-19T03:59:28+05:00: Weekly real_audio_20261018: fold01 AdditiveFrequencyEncoder epoch4, Val F1=0.7180.

- 2026-10-19T04:06:43+05:00: Weekly real_audio_20261018: fold01 AdditiveFrequencyEncoder epoch5, Val F1=0.7221.

- 2026-10-19T04:12:00+05:00: Heartbeat audit10/36: Additive/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.722063695. Оба checkpoint CPU-прочитаны:28 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. U-Net++/fold01 epoch1 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget7.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T04:15:50+05:00: Weekly real_audio_20261018: fold01 FrequencyUNetPlusPlus epoch1, Val F1=0.7219.

- 2026-10-19T04:24:47+05:00: Weekly real_audio_20261018: fold01 FrequencyUNetPlusPlus epoch2, Val F1=0.7332.

- 2026-10-19T04:33:44+05:00: Weekly real_audio_20261018: fold01 FrequencyUNetPlusPlus epoch3, Val F1=0.7353.

- 2026-10-19T04:42:35+05:00: Weekly real_audio_20261018: fold01 FrequencyUNetPlusPlus epoch4, Val F1=0.7351.

- 2026-10-19T04:51:23+05:00: Weekly real_audio_20261018: fold01 FrequencyUNetPlusPlus epoch5, Val F1=0.7425.

- 2026-10-19T05:00:00+05:00: Weekly real_audio_20261018: fold01 FrequencyLinkNet epoch1, Val F1=0.7052.

- 2026-10-19T05:08:30+05:00: Weekly real_audio_20261018: fold01 FrequencyLinkNet epoch2, Val F1=0.7185.

- 2026-10-19T05:12:00+05:00: Heartbeat audit11/36: U-Net++/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.742471742. Оба checkpoint CPU-прочитаны:104 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. LinkNet/fold01 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget8.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T05:17:01+05:00: Weekly real_audio_20261018: fold01 FrequencyLinkNet epoch3, Val F1=0.7128.

- 2026-10-19T05:25:30+05:00: Weekly real_audio_20261018: fold01 FrequencyLinkNet epoch4, Val F1=0.7196.

- 2026-10-19T05:34:00+05:00: Weekly real_audio_20261018: fold01 FrequencyLinkNet epoch5, Val F1=0.7307.

- 2026-10-19T05:41:21+05:00: Weekly real_audio_20261018: fold02 TabCNNBaseline epoch1, Val F1=0.6906.

- 2026-10-19T05:42:00+05:00: Второй полный fold обучения завершён,12/36. LinkNet/fold01 last=best epoch5/step8830/next_batch0/history5, ValF1=.730681818. Оба checkpoint CPU-прочитаны:87 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Все12 графиков fold00/01 проверены. Baseline/fold02 epoch2 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget8.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков и общего рейтинга.

- 2026-10-19T05:48:36+05:00: Weekly real_audio_20261018: fold02 TabCNNBaseline epoch2, Val F1=0.6910.

- 2026-10-19T05:55:48+05:00: Weekly real_audio_20261018: fold02 TabCNNBaseline epoch3, Val F1=0.6955.

- 2026-10-19T06:03:00+05:00: Weekly real_audio_20261018: fold02 TabCNNBaseline epoch4, Val F1=0.7008.

- 2026-10-19T06:10:13+05:00: Weekly real_audio_20261018: fold02 TabCNNBaseline epoch5, Val F1=0.7066.

- 2026-10-19T06:12:00+05:00: Heartbeat audit13/36: baseline/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.706591823. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Full/fold02 epoch1 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget9.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T06:17:48+05:00: Weekly real_audio_20261018: fold02 FullFrequencyUNet epoch1, Val F1=0.7309.

- 2026-10-19T06:25:12+05:00: Weekly real_audio_20261018: fold02 FullFrequencyUNet epoch2, Val F1=0.7263.

- 2026-10-19T06:32:38+05:00: Weekly real_audio_20261018: fold02 FullFrequencyUNet epoch3, Val F1=0.7226.

- 2026-10-19T06:40:03+05:00: Weekly real_audio_20261018: fold02 FullFrequencyUNet epoch4, Val F1=0.7268.

- 2026-10-19T06:47:35+05:00: Weekly real_audio_20261018: fold02 FullFrequencyUNet epoch5, Val F1=0.7328.

- 2026-10-19T06:55:17+05:00: Weekly real_audio_20261018: fold02 TruncatedFrequencyUNet epoch1, Val F1=0.5703.

- 2026-10-19T07:02:57+05:00: Weekly real_audio_20261018: fold02 TruncatedFrequencyUNet epoch2, Val F1=0.5930.

- 2026-10-19T07:10:33+05:00: Weekly real_audio_20261018: fold02 TruncatedFrequencyUNet epoch3, Val F1=0.6274.

- 2026-10-19T07:12:00+05:00: Heartbeat audit14/36: Full/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.732840222. Оба checkpoint CPU-прочитаны:42 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Truncated/fold02 epoch4 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget10.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T07:18:08+05:00: Weekly real_audio_20261018: fold02 TruncatedFrequencyUNet epoch4, Val F1=0.6085.

- 2026-10-19T07:25:29+05:00: Weekly real_audio_20261018: fold02 TruncatedFrequencyUNet epoch5, Val F1=0.6426.

- 2026-10-19T07:32:57+05:00: Weekly real_audio_20261018: fold02 AdditiveFrequencyEncoder epoch1, Val F1=0.7258.

- 2026-10-19T07:40:49+05:00: Weekly real_audio_20261018: fold02 AdditiveFrequencyEncoder epoch2, Val F1=0.7156.

- 2026-10-19T07:42:00+05:00: Heartbeat audit15/36: Truncated/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.642552437. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold02 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget11.01/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Отдельная read-only телеметрия GPU работает, stderr пуст; pinned-файлы не изменялись.

- 2026-10-19T07:48:39+05:00: Weekly real_audio_20261018: fold02 AdditiveFrequencyEncoder epoch3, Val F1=0.7209.

- 2026-10-19T07:56:06+05:00: Weekly real_audio_20261018: fold02 AdditiveFrequencyEncoder epoch4, Val F1=0.7166.

- 2026-10-19T08:03:36+05:00: Weekly real_audio_20261018: fold02 AdditiveFrequencyEncoder epoch5, Val F1=0.7263.

- 2026-10-19T08:12:00+05:00: Heartbeat audit16/36: Additive/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.726339561. Оба checkpoint CPU-прочитаны:28 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. U-Net++/fold02 epoch2 работает PID22884, heartbeat свежий, RAM в пределах6ГиБ, диск271ГиБ, budget11.48/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Отдельная телеметрия442замера/2209с,9.875CPUс включаястарт, текущаяGPU54C,28%,26.83Вт; нагрузка процесса наблюдения мала, но не нулевая.

- 2026-10-19T08:12:51+05:00: Weekly real_audio_20261018: fold02 FrequencyUNetPlusPlus epoch1, Val F1=0.7306.

- 2026-10-19T08:21:58+05:00: Weekly real_audio_20261018: fold02 FrequencyUNetPlusPlus epoch2, Val F1=0.7303.

- 2026-10-19T08:30:55+05:00: Weekly real_audio_20261018: fold02 FrequencyUNetPlusPlus epoch3, Val F1=0.7328.

- 2026-10-19T08:39:45+05:00: Weekly real_audio_20261018: fold02 FrequencyUNetPlusPlus epoch4, Val F1=0.7256.

- 2026-10-19T08:48:37+05:00: Weekly real_audio_20261018: fold02 FrequencyUNetPlusPlus epoch5, Val F1=0.7381.

- 2026-10-19T08:57:16+05:00: Weekly real_audio_20261018: fold02 FrequencyLinkNet epoch1, Val F1=0.7282.

- 2026-10-19T09:05:47+05:00: Weekly real_audio_20261018: fold02 FrequencyLinkNet epoch2, Val F1=0.7163.

- 2026-10-19T09:12:00+05:00: Heartbeat audit17/36: U-Net++/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.738093882. Оба checkpoint CPU-прочитаны:104 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. LinkNet/fold02 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget12.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T09:14:19+05:00: Weekly real_audio_20261018: fold02 FrequencyLinkNet epoch3, Val F1=0.7160.

- 2026-10-19T09:22:50+05:00: Weekly real_audio_20261018: fold02 FrequencyLinkNet epoch4, Val F1=0.7094.

- 2026-10-19T09:31:22+05:00: Weekly real_audio_20261018: fold02 FrequencyLinkNet epoch5, Val F1=0.7293.

- 2026-10-19T09:38:46+05:00: Weekly real_audio_20261018: fold03 TabCNNBaseline epoch1, Val F1=0.6772.

- 2026-10-19T09:42:00+05:00: Половина обучений18/36 завершена: все шесть моделей fold00/01/02. LinkNet/fold02 last=best epoch5/step8830/next_batch0/history5, ValF1=.729315628. Оба checkpoint CPU-прочитаны:87 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Все18 графиков проверены. Baseline/fold03 epoch2 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget12.99/45ч. Телеметрия: максимум температуры60C в08:57:10, только с началанаблюдения07:36. НаружныйTest закрыт; промежуточныеVal не используются для настройки/объявленияпобедителя; код/данные/бюджет/эпохи не менялись, GOAT не запускался.

- 2026-10-19T09:46:04+05:00: Weekly real_audio_20261018: fold03 TabCNNBaseline epoch2, Val F1=0.6945.

- 2026-10-19T09:53:23+05:00: Weekly real_audio_20261018: fold03 TabCNNBaseline epoch3, Val F1=0.6986.

- 2026-10-19T10:00:41+05:00: Weekly real_audio_20261018: fold03 TabCNNBaseline epoch4, Val F1=0.7038.

- 2026-10-19T10:07:58+05:00: Weekly real_audio_20261018: fold03 TabCNNBaseline epoch5, Val F1=0.7050.

- 2026-10-19T10:12:00+05:00: Heartbeat audit19/36: baseline/fold03 last=best epoch5/step8880/next_batch0/history5, ValF1=.704963699. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Full/fold03 epoch1 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget13.49/45ч. Шаг8880 соответствует1776 батчам/fold03. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T10:15:35+05:00: Weekly real_audio_20261018: fold03 FullFrequencyUNet epoch1, Val F1=0.7014.

- 2026-10-19T10:23:02+05:00: Weekly real_audio_20261018: fold03 FullFrequencyUNet epoch2, Val F1=0.7108.

- 2026-10-19T10:30:30+05:00: Weekly real_audio_20261018: fold03 FullFrequencyUNet epoch3, Val F1=0.7116.

- 2026-10-19T10:37:58+05:00: Weekly real_audio_20261018: fold03 FullFrequencyUNet epoch4, Val F1=0.7082.

- 2026-10-19T10:45:26+05:00: Weekly real_audio_20261018: fold03 FullFrequencyUNet epoch5, Val F1=0.7150.

- 2026-10-19T10:52:53+05:00: Weekly real_audio_20261018: fold03 TruncatedFrequencyUNet epoch1, Val F1=0.5489.

- 2026-10-19T11:00:12+05:00: Weekly real_audio_20261018: fold03 TruncatedFrequencyUNet epoch2, Val F1=0.6162.

- 2026-10-19T11:07:35+05:00: Weekly real_audio_20261018: fold03 TruncatedFrequencyUNet epoch3, Val F1=0.6253.

- 2026-10-19T11:12:00+05:00: Heartbeat audit20/36: Full/fold03 last=best epoch5/step8880/next_batch0/history5, ValF1=.714973972. Оба checkpoint CPU-прочитаны:42 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Truncated/fold03 epoch4 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget14.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T11:14:57+05:00: Weekly real_audio_20261018: fold03 TruncatedFrequencyUNet epoch4, Val F1=0.6418.

- 2026-10-19T11:22:19+05:00: Weekly real_audio_20261018: fold03 TruncatedFrequencyUNet epoch5, Val F1=0.6416.

- 2026-10-19T11:29:38+05:00: Weekly real_audio_20261018: fold03 AdditiveFrequencyEncoder epoch1, Val F1=0.6975.

- 2026-10-19T11:36:50+05:00: Weekly real_audio_20261018: fold03 AdditiveFrequencyEncoder epoch2, Val F1=0.7075.

- 2026-10-19T11:42:00+05:00: Heartbeat audit21/36: Truncated/fold03 last epoch5/step8880/next_batch0/history5, best epoch4/step7104/ValF1=.641798189. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold03 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget14.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T11:44:01+05:00: Weekly real_audio_20261018: fold03 AdditiveFrequencyEncoder epoch3, Val F1=0.6992.

- 2026-10-19T11:51:13+05:00: Weekly real_audio_20261018: fold03 AdditiveFrequencyEncoder epoch4, Val F1=0.7022.

- 2026-10-19T11:58:27+05:00: Weekly real_audio_20261018: fold03 AdditiveFrequencyEncoder epoch5, Val F1=0.6965.

- 2026-10-19T12:07:29+05:00: Weekly real_audio_20261018: fold03 FrequencyUNetPlusPlus epoch1, Val F1=0.7080.

- 2026-10-19T12:12:00+05:00: Heartbeat audit22/36: Additive/fold03 last epoch5/step8880/next_batch0/history5, best epoch2/step3552/ValF1=.707498540. Оба checkpoint CPU-прочитаны:28 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. U-Net++/fold03 epoch2 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget15.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T12:16:23+05:00: Weekly real_audio_20261018: fold03 FrequencyUNetPlusPlus epoch2, Val F1=0.7116.

- 2026-10-19T12:25:16+05:00: Weekly real_audio_20261018: fold03 FrequencyUNetPlusPlus epoch3, Val F1=0.7139.

- 2026-10-19T12:34:09+05:00: Weekly real_audio_20261018: fold03 FrequencyUNetPlusPlus epoch4, Val F1=0.7139.

- 2026-10-19T12:43:00+05:00: Heartbeat audit23/36: U-Net++/fold03 last=best epoch5/step8880/next_batch0/history5, ValF1=.719448682. Оба checkpoint CPU-прочитаны:104 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. LinkNet/fold03 epoch1 реально начал шаги под PID22884, heartbeat свежий, RAM в пределах6ГиБ, диск271ГиБ, budget16.00/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T12:43:03+05:00: Weekly real_audio_20261018: fold03 FrequencyUNetPlusPlus epoch5, Val F1=0.7194.

- 2026-10-19T12:51:46+05:00: Weekly real_audio_20261018: fold03 FrequencyLinkNet epoch1, Val F1=0.6789.

- 2026-10-19T13:00:20+05:00: Weekly real_audio_20261018: fold03 FrequencyLinkNet epoch2, Val F1=0.7130.

- 2026-10-19T13:08:54+05:00: Weekly real_audio_20261018: fold03 FrequencyLinkNet epoch3, Val F1=0.6995.

- 2026-10-19T13:17:33+05:00: Weekly real_audio_20261018: fold03 FrequencyLinkNet epoch4, Val F1=0.7033.

- 2026-10-19T13:26:08+05:00: Weekly real_audio_20261018: fold03 FrequencyLinkNet epoch5, Val F1=0.7120.

- 2026-10-19T13:33:35+05:00: Weekly real_audio_20261018: fold04 TabCNNBaseline epoch1, Val F1=0.6581.

- 2026-10-19T13:40:51+05:00: Weekly real_audio_20261018: fold04 TabCNNBaseline epoch2, Val F1=0.6716.

- 2026-10-19T13:42:00+05:00: Четыре folds обучения завершены,24/36. LinkNet/fold03 last epoch5/step8880/next_batch0/history5, best epoch2/step3552/ValF1=.712974103. Оба checkpoint CPU-прочитаны:87 состояний Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Все24 графика fold00–03 просмотрены. Baseline/fold04 epoch3 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget16.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков и общего рейтинга.

- 2026-10-19T13:48:10+05:00: Weekly real_audio_20261018: fold04 TabCNNBaseline epoch3, Val F1=0.6679.

- 2026-10-19T13:55:28+05:00: Weekly real_audio_20261018: fold04 TabCNNBaseline epoch4, Val F1=0.6645.

- 2026-10-19T14:02:46+05:00: Weekly real_audio_20261018: fold04 TabCNNBaseline epoch5, Val F1=0.6770.

- 2026-10-19T14:10:21+05:00: Weekly real_audio_20261018: fold04 FullFrequencyUNet epoch1, Val F1=0.6939.

- 2026-10-19T14:12:00+05:00: Heartbeat audit25/36: baseline/fold04 last=best epoch5/step8880/next_batch0/history5, ValF1=.677031378. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Full/fold04 epoch2 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget17.49/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T14:17:49+05:00: Weekly real_audio_20261018: fold04 FullFrequencyUNet epoch2, Val F1=0.6868.

- 2026-10-19T14:25:18+05:00: Weekly real_audio_20261018: fold04 FullFrequencyUNet epoch3, Val F1=0.6754.

- 2026-10-19T14:32:46+05:00: Weekly real_audio_20261018: fold04 FullFrequencyUNet epoch4, Val F1=0.6850.

- 2026-10-19T14:40:12+05:00: Weekly real_audio_20261018: fold04 FullFrequencyUNet epoch5, Val F1=0.6782.

- 2026-10-19T14:42:00+05:00: Heartbeat audit26/36: Full/fold04 last epoch5/step8880/next_batch0/history5, best epoch1/step1776/ValF1=.693861431. Оба checkpoint CPU-прочитаны:42 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Truncated/fold04 epoch1 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget17.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T14:47:42+05:00: Weekly real_audio_20261018: fold04 TruncatedFrequencyUNet epoch1, Val F1=0.5465.

- 2026-10-19T14:55:03+05:00: Weekly real_audio_20261018: fold04 TruncatedFrequencyUNet epoch2, Val F1=0.5825.

- 2026-10-19T15:02:29+05:00: Weekly real_audio_20261018: fold04 TruncatedFrequencyUNet epoch3, Val F1=0.5835.

- 2026-10-19T15:09:50+05:00: Weekly real_audio_20261018: fold04 TruncatedFrequencyUNet epoch4, Val F1=0.6136.

- 2026-10-19T15:17:13+05:00: Weekly real_audio_20261018: fold04 TruncatedFrequencyUNet epoch5, Val F1=0.6229.

- 2026-10-19T15:24:33+05:00: Weekly real_audio_20261018: fold04 AdditiveFrequencyEncoder epoch1, Val F1=0.6886.

- 2026-10-19T15:31:45+05:00: Weekly real_audio_20261018: fold04 AdditiveFrequencyEncoder epoch2, Val F1=0.6889.

- 2026-10-19T15:38:55+05:00: Weekly real_audio_20261018: fold04 AdditiveFrequencyEncoder epoch3, Val F1=0.6769.

- 2026-10-19T15:42:00+05:00: Heartbeat audit27/36: Truncated/fold04 last=best epoch5/step8880/next_batch0/history5, ValF1=.622889498. Оба checkpoint CPU-прочитаны:24 состояния Adam, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold04 epoch4 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget18.99/45ч. Протокол/эпохи/данные/код не менялись; наружныйTest закрыт, GOAT не запускался. Промежуточные Val не используются для изменения последующих запусков.

- 2026-10-19T15:46:09+05:00: Weekly real_audio_20261018: fold04 AdditiveFrequencyEncoder epoch4, Val F1=0.6752.

- 2026-10-19T15:53:21+05:00: Weekly real_audio_20261018: fold04 AdditiveFrequencyEncoder epoch5, Val F1=0.6776.

- 2026-10-19T16:02:22+05:00: Weekly real_audio_20261018: fold04 FrequencyUNetPlusPlus epoch1, Val F1=0.6981.

- 2026-10-19T16:11:16+05:00: Weekly real_audio_20261018: fold04 FrequencyUNetPlusPlus epoch2, Val F1=0.7006.

- 2026-10-19T16:12:00+05:00: Heartbeat audit28/36: Additive/fold04 last epoch5/step8880/next_batch0/history5, best epoch2/step3552/ValF1=.688851542. Оба checkpoint CPU-прочитаны:28 состояний Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. U-Net++/fold04 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget19.49/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T16:20:11+05:00: Weekly real_audio_20261018: fold04 FrequencyUNetPlusPlus epoch3, Val F1=0.6850.

- 2026-10-19T16:29:07+05:00: Weekly real_audio_20261018: fold04 FrequencyUNetPlusPlus epoch4, Val F1=0.6907.

- 2026-10-19T16:38:03+05:00: Weekly real_audio_20261018: fold04 FrequencyUNetPlusPlus epoch5, Val F1=0.6896.

- 2026-10-19T16:42:00+05:00: Heartbeat audit29/36: U-Net++/fold04 last epoch5/step8880/next_batch0/history5, best epoch2/step3552/ValF1=.700553332. Оба checkpoint CPU-прочитаны:104 состояния Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. LinkNet/fold04 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск271ГиБ, budget19.98/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T16:46:48+05:00: Weekly real_audio_20261018: fold04 FrequencyLinkNet epoch1, Val F1=0.6731.

- 2026-10-19T16:55:25+05:00: Weekly real_audio_20261018: fold04 FrequencyLinkNet epoch2, Val F1=0.6829.

- 2026-10-19T17:04:03+05:00: Weekly real_audio_20261018: fold04 FrequencyLinkNet epoch3, Val F1=0.6735.

- 2026-10-19T17:12:40+05:00: Weekly real_audio_20261018: fold04 FrequencyLinkNet epoch4, Val F1=0.6830.

- 2026-10-19T17:21:17+05:00: Weekly real_audio_20261018: fold04 FrequencyLinkNet epoch5, Val F1=0.6761.

- 2026-10-19T17:28:45+05:00: Weekly real_audio_20261018: fold05 TabCNNBaseline epoch1, Val F1=0.7051.

- 2026-10-19T17:36:04+05:00: Weekly real_audio_20261018: fold05 TabCNNBaseline epoch2, Val F1=0.7027.

- 2026-10-19T17:42:00+05:00: Heartbeat audit30/36: завершены все модели fold00–04. LinkNet/fold04 last epoch5/step8880/next_batch0/history5, best epoch4/step7104/ValF1=.682999290. Оба checkpoint CPU-прочитаны:87 состояний Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. Baseline/fold05 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск270.8ГиБ, budget20.98/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T17:43:22+05:00: Weekly real_audio_20261018: fold05 TabCNNBaseline epoch3, Val F1=0.6969.

- 2026-10-19T17:50:37+05:00: Weekly real_audio_20261018: fold05 TabCNNBaseline epoch4, Val F1=0.6981.

- 2026-10-19T17:57:54+05:00: Weekly real_audio_20261018: fold05 TabCNNBaseline epoch5, Val F1=0.6975.

- 2026-10-19T18:05:34+05:00: Weekly real_audio_20261018: fold05 FullFrequencyUNet epoch1, Val F1=0.7069.

- 2026-10-19T18:12:00+05:00: Heartbeat audit31/36: Baseline/fold05 last epoch5/step8885/next_batch0/history5, best epoch1/step1777/ValF1=.705089472. Оба checkpoint CPU-прочитаны:24 состояния Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. Full/fold05 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск270.8ГиБ, budget21.48/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T18:13:03+05:00: Weekly real_audio_20261018: fold05 FullFrequencyUNet epoch2, Val F1=0.6932.

- 2026-10-19T18:20:32+05:00: Weekly real_audio_20261018: fold05 FullFrequencyUNet epoch3, Val F1=0.6884.

- 2026-10-19T18:28:00+05:00: Weekly real_audio_20261018: fold05 FullFrequencyUNet epoch4, Val F1=0.6773.

- 2026-10-19T18:35:28+05:00: Weekly real_audio_20261018: fold05 FullFrequencyUNet epoch5, Val F1=0.6843.

- 2026-10-19T18:42:00+05:00: Heartbeat audit32/36: Full/fold05 last epoch5/step8885/next_batch0/history5, best epoch1/step1777/ValF1=.706893110. Оба checkpoint CPU-прочитаны:42 состояния Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. Truncated/fold05 работает PID22884, heartbeat свежий, RAM около1ГиБ, диск270.8ГиБ, budget21.98/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T18:42:57+05:00: Weekly real_audio_20261018: fold05 TruncatedFrequencyUNet epoch1, Val F1=0.5714.

- 2026-10-19T18:50:20+05:00: Weekly real_audio_20261018: fold05 TruncatedFrequencyUNet epoch2, Val F1=0.6096.

- 2026-10-19T18:57:39+05:00: Weekly real_audio_20261018: fold05 TruncatedFrequencyUNet epoch3, Val F1=0.6250.

- 2026-10-19T19:04:59+05:00: Weekly real_audio_20261018: fold05 TruncatedFrequencyUNet epoch4, Val F1=0.6332.

- 2026-10-19T19:12:22+05:00: Weekly real_audio_20261018: fold05 TruncatedFrequencyUNet epoch5, Val F1=0.6366.

- 2026-10-19T19:12:00+05:00: Heartbeat audit33/36: Truncated/fold05 last=best epoch5/step8885/next_batch0/history5, ValF1=.636597896. Оба checkpoint CPU-прочитаны:24 состояния Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. Additive/fold05 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск270.7ГиБ, budget22.48/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T19:19:43+05:00: Weekly real_audio_20261018: fold05 AdditiveFrequencyEncoder epoch1, Val F1=0.6881.

- 2026-10-19T19:26:54+05:00: Weekly real_audio_20261018: fold05 AdditiveFrequencyEncoder epoch2, Val F1=0.6849.

- 2026-10-19T19:34:06+05:00: Weekly real_audio_20261018: fold05 AdditiveFrequencyEncoder epoch3, Val F1=0.6763.

- 2026-10-19T19:41:16+05:00: Weekly real_audio_20261018: fold05 AdditiveFrequencyEncoder epoch4, Val F1=0.6641.

- 2026-10-19T19:48:29+05:00: Weekly real_audio_20261018: fold05 AdditiveFrequencyEncoder epoch5, Val F1=0.6756.

- 2026-10-19T19:57:31+05:00: Weekly real_audio_20261018: fold05 FrequencyUNetPlusPlus epoch1, Val F1=0.7061.

- 2026-10-19T20:06:24+05:00: Weekly real_audio_20261018: fold05 FrequencyUNetPlusPlus epoch2, Val F1=0.6926.

- 2026-10-19T20:12:00+05:00: Heartbeat audit34/36: Additive/fold05 last epoch5/step8885/next_batch0/history5, best epoch1/step1777/ValF1=.688141663. Оба checkpoint CPU-прочитаны:28 состояний Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. U-Net++/fold05 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск270.6ГиБ, budget23.48/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T20:15:17+05:00: Weekly real_audio_20261018: fold05 FrequencyUNetPlusPlus epoch3, Val F1=0.6856.

- 2026-10-19T20:24:10+05:00: Weekly real_audio_20261018: fold05 FrequencyUNetPlusPlus epoch4, Val F1=0.6733.

- 2026-10-19T20:33:04+05:00: Weekly real_audio_20261018: fold05 FrequencyUNetPlusPlus epoch5, Val F1=0.6797.

- 2026-10-19T20:41:47+05:00: Weekly real_audio_20261018: fold05 FrequencyLinkNet epoch1, Val F1=0.6993.

- 2026-10-19T20:42:00+05:00: Heartbeat audit35/36: U-Net++/fold05 last epoch5/step8885/next_batch0/history5, best epoch1/step1777/ValF1=.706108865. Оба checkpoint CPU-прочитаны:104 состояния Adam, LR=.0003/WD0, конечные веса, SHA совпали с result.json; график визуально просмотрен. Последняя модель LinkNet/fold05 работает PID22884, heartbeat свежий, RAM<1ГиБ, диск270.6ГиБ, budget23.98/45ч. Закреплённые код/данные/протокол не менялись; наружныйTest закрыт, GOAT не запускался.

- 2026-10-19T20:50:25+05:00: Weekly real_audio_20261018: fold05 FrequencyLinkNet epoch2, Val F1=0.6977.

- 2026-10-19T20:59:02+05:00: Weekly real_audio_20261018: fold05 FrequencyLinkNet epoch3, Val F1=0.6900.

- 2026-10-19T21:07:37+05:00: Weekly real_audio_20261018: fold05 FrequencyLinkNet epoch4, Val F1=0.6867.

- 2026-10-19T21:16:12+05:00: Weekly real_audio_20261018: fold05 FrequencyLinkNet epoch5, Val F1=0.6846.

- 2026-10-19T21:24:19+05:00: Weekly45 real_audio_20261018 complete; final visual PDF review pending; no next training.

- 2026-10-19T21:49:00+05:00: Weekly real_audio_20261018 полностью завершён и проверен. LinkNet/fold05 last epoch5/step8885/history5, best epoch1/step1777/ValF1=.699308630; график просмотрен. Финальный CPUаудит72checkpoint: SHA, подписи, Adam/RNG/конечность,5эпох, разные длиныfold и36freshinitial корректны.2142outerreceipts проверены,36best закреплены раньше первой наружной оценки; pairedbootstrap1000seed42 и pooledconfusion совпали.18Test,12новых+6прежнихtransfer,6пилотов подтверждены; все25PDFстраниц просмотрены (16новых сейчас),11пт минимум,pdf_checks закрыты. Итог FINAL_SUMMARY.md и final_audit/audit.json внеGit. ГлавныйGuitarSetmeanF1 Full=.717031, U-Net++=.716701, baseline=.699291; рекомендуем Full вместо U-Net++ при близком качестве и меньшем измеренном времени обучения. SynthTabTest и перенос представлены отдельно. Ledger88754.588с=24.65405/45GPUч, не промежуточный parentstatus. Телеметрия штатно завершена,9925замеров сохранены. Незавершённого в плане нет; u-net-linknet приостановлена, новых опытов/GOAT не запускать. Первый отдельный CPUаудит не записал итог из-за отсутствия tzdata: внешний скрипт исправлен на явный UTC+05, повторная CPUпроверка успешна; pinnedкод и результаты опыта не менялись.

- 2026-10-19T23:37:00+05:00: По просьбе Лизы подготовлен полный отчёт осеннего этапа третьего семестра (запрос с сентября, подтверждённая новая хронология11–19октября). Лиза уточнила: всё обучение с осени. Отдельные сентябрьские прогоны не выдуманы; архивные майско-июньские результаты отделены как предыстория. Каталог reports/semester3_20260901_20261019 внеGit:18-страничный PDF, Markdown, таблицы из JSON, график performerbootstrap, facts.json,16групп источников с SHA, снимок исходного журнала, скрипт и отдельный CPUмонитор. Проверены26Dev+36GuitarSet=62основных пятиэпохных обучения; пилоты/fixtures отдельно. Условия, смена рангов, отрицательные опыты LR/WD, диагностика, mmap-профилирование, реальные данные, бюджеты, ограничения и GOAT описаны причинной цепочкой. Все18актуальных PNGстраниц просмотрены, текст от11пт, кириллица проверена; pdf_checks закрыт после просмотра. Новых обучений/inference/загрузок не было, u-net-linknet остаётся приостановленной.

- 2026-10-21T22:12:00+05:00: Лиза явно утвердила новый GOAT-план (три свежие базы, замороженные признаки, temporal BiMamba-1, ограниченный поиск, отдельные72 GPUч) и попросила монитор. Изолированный goat_stage, config и SHA-регистрация внеGit созданы; PyGuitarPro0.10.1/mido1.3.3 установлены только в отдельный target-каталог. 15 CPU-тестов допуска прошли. Read-only проверены172 исполнения:4 кандидата,168 в карантине по первой причине, Test0/7; причины проверяются без подмены timing/струн. Полная ZIP CRC/распаковка выполняется в отдельный source_v1 с receipts и ресурсным монитором. Панель127.0.0.1:8765 запущена и визуально показывает активный GOAT PID23136. Обучение/WSL/Mamba не запускались, расход0/72GPUч. Старые pinned-файлы/данные/бюджеты не менялись, u-net-linknet остаётся приостановленной. Реализация GPU-очереди ожидает успешного допуска данных.

- 2026-10-21T22:16:00+05:00: GOAT CPU-подготовка завершена штатно за125.1с. CRC/SHA всех2039 извлечённых файлов (16 199 952 717 байт) успешны; __MACOSX пропущен. Отдельный review PID19224 завершён:24WAV четырёх кандидатов полностью декодированы, два8сWAV и два PNG waveform/GP-разметки сохранены, оба PNG визуально просмотрены. Test0/7:35/60/103/118 содержат dead notes,152/156/166 имеют перекрывающиеся MIDI события одинакового pitch/канала. Сырые note-on counts и GPтипы сохранены в evidence.json; не объявлять датасет повреждённым. data_admission.json admitted=false, REPORT.md и SHA-индекс внеGit. Обучение остановлено по утверждённому условию допуска, не по бюджету; GPU0/72ч. WSL/Mamba/основная GPU-очередь пока не реализованы/не запускались; повторяющая GOAT-автоматизация не создана, прежняя GuitarSet не возобновлялась. Нужна проверенная карта GP↔fine-aligned MIDI либо отдельно согласованное изменение протокола; струны/тишину/overlaps не угадывали.

- 2026-10-21T22:49:00+05:00: По просьбе Лизы обработка продолжена, время сессии не является остановкой. Полный lossless-аудит172GP/MIDI обнаружил реальные различия событий: у94/152 aligned-исполнений нарушен pitch-count bijection; event ledgers сохранены. Реализован exact frame-target v3 с30тестами, но Test всё ещё0/7. Лиза ЯВНО разрешила маски неизвестных целей с отчётом покрытия. masked_v4 остановлен на стереоitem115; отдельная v5 сохранила старые receipts и использует прежний arithmetic-mean mono-контракт. Полностью декодированы все1032DI/amp, score/PCM-компоненты проверены, состав36Train/9Val/3Test (118/152/166), покрытие string-frame48.3935/36.0307/30.1210%. Нет угадывания пропущенных времён/струн: неизвестно255, не тишина25; потерянный event консервативно маскирует возможные GP-струны целиком. Log-Mel288версий готов CPU за38.8с, RAMпик1.2ГБ, GPUнеиспользован. Подготовлены masked loss, temporal blocks17, frozen features, Mamba/pointwise головы и exact-checkpoint engine;44CPUтеста прошли, Adam/Dropout resume побитовый. Отдельная Ubuntu WSL2 импортирована с проверкой официальногоSHA, драйвер/power plan не менялись; ставится PyTorch2.5.1+cu121 и official Mamba1 из2.2.4. CPUподготовка выполнялась отдельным наблюдаемым процессом параллельно загрузке WSLпакетов, без CUDA. GPUсовместимость/пилоты/66чдопуск/основное обучение ещё не выполнены. Лиза оставляет ПК до завтра и просит30мин heartbeat после фактического старта; создать именно новый GOAT, прежнюю u-net-linknet не возобновлять.

- 2026-11-09T18:13:20+05:00: GOAT end-to-end goat_e2e_20261109 допущен. Шесть пилотов на общем батче 16 подтвердили обновление свёрточных и Mamba-весов и точное CUDA-возобновление. 61 существующий CPU-тест и отдельные проверки покадрового совпадения и маскированных метрик прошли. Измеренный прогноз 15,21 активного GPU-часа с запасом 30%, отдельный лимит 72 ч. Очередь из 18 запусков началась, Test закрыт до реестра. Панель http://127.0.0.1:8765, результаты D:/DATA/GuitarTabsTranscription/goat/goat_e2e_20261109.

- 2026-11-09T20:48:18+05:00: goat_e2e_20261109, первые 6/18 завершены: TabCNN, три пары seed42/43/44. Validation Tab F1 покадровой 0,16100/0,16618/0,16476, Mamba 0,15346/0,16724/0,16224. Начат U-Net. Test закрыт, расход около 2,64/72 активных GPU-ч.

- 2026-11-09T23:11:09+05:00: После отключения электричества возобновлён goat_e2e_20261109. Последний heartbeat 21:24:27 +05, Windows загружена в 23:06:54. Повторно проверены SHA закреплённого кода, манифест, семь завершённых прогонов и checkpoint U-Net pointwise seed43: step15000, epoch4, next_batch1952, 42 состояния AdamW, конечные веса и CUDA RNG. Восстановлен тот же счётчик с 11694,8766575 с (3,2486 ч), без начисления за отключение. Подтверждён свежий step15068 пятой эпохи. Монитор HTTP 200, Test закрыт.

- 2026-11-10T02:12:15+05:00: goat_e2e_20261109, 14/18 завершены. Для Full U-Net Validation Tab F1 покадровой 0,15835/0,15797/0,16178, Mamba 0,16267/0,16058/0,16084. Выполняется Truncated U-Net, Test закрыт, расход 6,28 GPU-ч.

- 2026-11-10T03:42:46+05:00: goat_e2e_20261109, завершены 18/18 обучений по пять эпох. Закреплён final_registry.json с SHA checkpoint; первые задачи повторной Test-оценки созданы после реестра. Validation Tab F1 Truncated U-Net: покадровая 0,15199/0,15194/0,14822, Mamba 0,15757/0,16651/0,17193. Расход к началу оценки 7,78 GPU-ч.

- 2026-11-10T05:15:26+05:00: goat_e2e_20261109 полностью завершён. 18 обучений по пять эпох, 36 checkpoint проверены по SHA, 18 оценок после реестра, GPU 9,21 ч. Test Tab F1 покадровая → Mamba: TabCNN 0,3514 → 0,3890, U-Net 0,3376 → 0,3564, Truncated U-Net 0,3511 → 0,3478. PDF/Markdown/JSON в D:/DATA/GuitarTabsTranscription/goat/goat_e2e_20261109/final_report_v1. Все 33 страницы PDF отрендерены и визуально проверены, текст от 11 пт, сохранены pdf_checks.json и report_complete.json. Монитор показывает завершение.

- 2026-11-10T13:20:39+05:00: Допущен guitarset_e2e_20261110. Зафиксирован ранее определённый fold00 (Train 238 записей, Val 60, Test 59), преобразование меток 6→1 в 1→6, отдельный 72-часовой счётчик. Шесть CUDA-пилотов на батче16 подтвердили точное возобновление; прогноз 7,98 GPU-ч с запасом. Все 18 запусков перед Test. Выводы GOAT сохранены в D:/DATA/GuitarTabsTranscription/guitarset/guitarset_e2e_20261110/GOAT_FINDINGS.md. Монитор http://127.0.0.1:8765.

- 2026-11-10T17:28:55+05:00: guitarset_e2e_20261110 завершён. 18 обучений по 5 эпох и 18 оценок после закрепления реестра. Проверены 36 checkpoint и 32 страницы PDF. Test Tab F1 покадровая → Mamba: TabCNN 0,6927 → 0,7054, U-Net 0,6860 → 0,7351, Truncated U-Net 0,5786 → 0,7314. Всего 4,18 активных GPU-ч. Отчёт и JSON: D:/DATA/GuitarTabsTranscription/guitarset/guitarset_e2e_20261110/final_report_v1. Монитор показывает завершение.

- 2026-11-10T22:54:41+05:00: Зарегистрирован guitarset_followup_20261110. 60 переносов (fold01–05), 12 контролей и три position-loss, отдельный лимит 24 GPU-ч, допуск 22 ч. 61 CPU-тест и fixtures потерь, масок, унисонов и поля зрения прошли. Четыре базовых CUDA-пилота подтвердили точное возобновление. Допущен fold01, прогноз с запасом 4,49 ч на первый блок, Test закрыт до реестра. Монитор HTTP 200, вкладка открыта.

- 2026-11-10T23:54:15+05:00: guitarset_followup_20261110 возобновлён после выключения ПК в 23:48:42 +05. Проверены исходная регистрация, SHA кода и кэша Train/Val, три готовых fit и текущий checkpoint U-Net Mamba seed42, step7000, epoch4, next_batch320, 92 состояния AdamW и CUDA RNG. Повторены 46 несохранённых шагов. Счётчик сохранён с 3403,0071422 с, время выключения не добавлено. Свежий step7123, пятая эпоха, монитор HTTP200 открыт в Google Chrome.

- 2026-11-11T02:00:30+05:00: guitarset_followup_20261110. transfer, фолд 01: 12 обучений и оценок, реестр закреплён до Test. Расход 3.06 GPU-ч.

- 2026-11-11T04:59:45+05:00: guitarset_followup_20261110. transfer, фолд 02: 12 обучений и оценок, реестр закреплён до Test. Расход 6.05 GPU-ч.

- 2026-11-11T07:58:13+05:00: guitarset_followup_20261110. transfer, фолд 03: 12 обучений и оценок, реестр закреплён до Test. Расход 9.03 GPU-ч.

- 2026-11-11T10:59:27+05:00: guitarset_followup_20261110. transfer, фолд 04: 12 обучений и оценок, реестр закреплён до Test. Расход 12.05 GPU-ч.

- 2026-11-11T13:58:36+05:00: guitarset_followup_20261110. transfer, фолд 05: 12 обучений и оценок, реестр закреплён до Test. Расход 15.03 GPU-ч.

- 2026-11-11T17:04:57+05:00: guitarset_followup_20261110. controls, фолд 01: 12 обучений и оценок, реестр закреплён до Test. Расход 18.14 GPU-ч.

- 2026-11-11T18:00:10+05:00: guitarset_followup_20261110. position, фолд 01: 3 обучений и оценок, реестр закреплён до Test. Расход 19.06 GPU-ч.

- 2026-11-11T18:14:49+05:00: guitarset_followup_20261110 полностью завершён. 75 обучений и 75 оценок после реестров, шесть диагностик GOAT Validation, 19,06 GPU-ч из 24. Средний Test Tab F1 на пяти новых фолдах: U-Net 0,6838 → 0,7335, Truncated U-Net 0,5749 → 0,7340, прирост во всех 30 парах. На фолде01 Mamba минус свёртка: +0,0017 и +0,0294. Position loss: +0,0002 Tab F1 и −0,0019 TDR неоднозначных позиций на Test. Исправлена ошибка сборки отчёта при добавлении сводки; повторные обучения не потребовались. 150 checkpoint и 36 страниц PDF проверены. Отчёт: D:/DATA/GuitarTabsTranscription/guitarset/guitarset_followup_20261110/final_report_v2. Монитор показывает завершение.

- 2026-11-29T17:49:31+05:00: Добавлена TruncatedUNetMamba по схеме Вали. Общий покадровый Truncated U-Net объединяет три уровня в 1792 признака. Двунаправленная Mamba-1 получает [B,T,1792], шесть голов возвращают [B,T,6,26] в порядке струн 6→1. Статистики BatchNorm фиксированы, масштаб и смещение обучаемы. Пройдены 68 тестов GOAT (7 новых), 3 теста pooling и 13 тестов моделей и визуализатора. Синтетическая проверка CUDA в WSL с mamba-ssm 2.2.4 на 8 кадрах прошла с градиентами по всей модели. 40 846 236 параметров, 467 МиБ пиковых CUDA-аллокаций на синтетическом батче B=1. 23 SHA исходников зарегистрированной серии GuitarSet follow-up совпали.

- 2026-11-29T18:48:22+05:00: truncated_mamba_20261129. Прогноз с запасом 4.60 GPU-ч при B=16. Серия допущена.

- 2026-11-29T21:40:14+05:00: truncated_mamba_20261129. Закреплены 9 пар last/best и завершены 9 оценок. Расход 2.90 GPU-ч.

- 2026-11-29T21:43:46+05:00: truncated_mamba_20261129. Завершены 9 обучений по 5 эпох и 9 оценок GuitarSet fold01. Test открыт после реестра и проверки SHA 18 checkpoint. Средний Test Tab F1 покадровой модели 0,5356, Mamba до объединения 0,7111, Mamba после объединения 0,6265. Разница между Mamba-вариантами −0,0845, прежняя модель выше на всех seed. Расход 2,896 GPU-ч. Отчёт PDF/Markdown/JSON, 17 страниц визуально проверены, минимум 11 пт. Монитор показывает завершение. D:\DATA\GuitarTabsTranscription\guitarset\truncated_mamba_20261129\final_report_v1

- 2026-11-29T22:55:22+05:00: guitarset_mamba_width_scales_20261129. Прогноз с запасом 36.45 GPU-ч, B=16. Основная серия не допущена.

- 2026-11-29T22:58:23+05:00: guitarset_mamba_width_scales_20261129. Четыре пилота GuitarSet fold01 прошли на B=16 с побитовым CUDA-возобновлением. Подтверждены все пять манифестов, 73 CPU-теста Windows и семь целевых тестов WSL. Базовый прогноз 28,01 GPU-ч, с запасом 36,45 ч при пороге 34 ч. Затрачено 2,67 активных GPU-минуты. Основные обучения и Test не запускались. Готовы PDF/Markdown/JSON, восемь страниц PDF визуально проверены. D:\DATA\GuitarTabsTranscription\guitarset\guitarset_mamba_width_scales_20261129\pilot_report_v1

- 2026-11-29T23:02:21+05:00: guitarset_mamba_width_scales_20261129_run. Пользователь разрешил основную серию. Допуск 37 GPU-ч, предел 39 ч. Четыре пилота перенесены с расходом 2.67 GPU-мин, прогноз 36.45 GPU-ч.

- 2026-11-29T23:02:39+05:00: guitarset_mamba_width_scales_20261129_run_v2. Пользователь разрешил основную серию. Допуск 37 GPU-ч, предел 39 ч. Четыре пилота перенесены с расходом 2.67 GPU-мин, прогноз 36.45 GPU-ч.

- 2026-11-30T06:56:10+05:00: guitarset_mamba_width_scales_20261129_run_v2. Готовы 30 запусков ширины 128. Пересчитанный прогноз с запасом 31.53 GPU-ч.

- 2026-11-30T23:55:48+05:00: guitarset_mamba_width_scales_20261129_run_v2. Готовы 60 обучений и оценок. Расход 24.92 GPU-ч.

- 2026-12-01T00:00:14+05:00: guitarset_mamba_width_scales_20261129_run_v2. Завершены 60 обучений по пять эпох и 60 оценок GuitarSet fold01–05. Проверены SHA 120 checkpoint и хронология: Test после глобального реестра из 60 fits. Средний Test Tab F1: 128 все 0,6054, 128 глубокий 0,6092, 1792 все 0,6451, 1792 глубокий 0,6602. У 1792 с глубоким уровнем +0,0510 к 128 на пяти фолдах. Расход 24,924 GPU-ч, включая 2,67 минуты пилотов. Отчёт PDF/Markdown/JSON, проверены 24 страницы, монитор показывает завершение. D:\DATA\GuitarTabsTranscription\guitarset\guitarset_mamba_width_scales_20261129_run_v2\final_report_v1
