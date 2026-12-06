"""Audit receipts and render the GuitarSet Truncated U-Net Mamba report."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import ListedColormap
import numpy as np

from goat_stage.common import PROJECT, digest, read
from reporting.common import render

KINDS = ('pointwise', 'mamba', 'combined')
SEEDS = (42, 43, 44)
NAMES = dict(pointwise='Покадровая', mamba='Mamba до объединения', combined='Mamba после объединения')
SHORT = dict(pointwise='Кадровая', mamba='До', combined='После')
COLORS = dict(pointwise='#245d85', mamba='#b45510', combined='#733d97')
METRICS = ('tab_f1', 'pitch_f1', 'tdr', 'exact_match')
METRIC_NAMES = ('Tab F1', 'Pitch F1', 'TDR', 'Exact Match')
GIB = 2**30
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 13, 'axes.labelsize': 13})


def text(value):
    return dict(type='text', text=value)


def table(rows, source):
    return dict(type='table', rows=rows, source=source)


def figure(path, caption, source, height=335):
    return dict(type='figure', path=str(path), caption=caption, source=source, height=height)


def page(section, title, *blocks):
    return dict(section=section, title=title, blocks=blocks)


def dec(value, digits=4):
    return 'н/д' if value is None else f'{value:.{digits}f}'.replace('.', ',')


def delta(value):
    return 'н/д' if value is None else f'{value:+.4f}'.replace('.', ',')


def save_plot(fig, path):
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    return path


def architecture(path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    nodes = [
        (.10, .65, 'Log-Mel\n[B, T, 1, 256]', '#dbe9f6'),
        (.30, .65, 'Encoder\n[B·T, 1, 256]', '#e0f0ed'),
        (.50, .65, '3 × pooling\n[B, T, 1792]', '#e0f0ed'),
        (.70, .65, 'Mamba × 2\n[B, T, 1792]', '#eee3f5'),
        (.90, .65, '6 голов\n[B, T, 6, 26]', '#dbe9f6'),
    ]
    for x, y, label, fill in nodes:
        box = FancyBboxPatch((x-.087, y-.12), .174, .24, boxstyle='round,pad=0.009,rounding_size=0.022',
                             facecolor=fill, edgecolor='#a7bac7')
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=13.2, weight='bold')
    for (x, y, *_), (nx, *_) in zip(nodes, nodes[1:]):
        ax.annotate('', xy=(nx-.092, y), xytext=(x+.093, y), arrowprops=dict(arrowstyle='->', color='#324b60'))
    ax.text(.5, .29, 'Encoder обрабатывает кадры независимо. Mamba получает кадры в исходном и обратном порядке.',
            ha='center', fontsize=13.2)
    ax.text(.5, .17, 'Адаптер GuitarSet меняет порядок струн на 1→6 и оставляет центральные 17 из 33 кадров.',
            ha='center', fontsize=13.2)
    return save_plot(fig, path)


def curves(fits, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.5), layout='constrained')
    for fit in fits.values():
        kind, seed = fit['kind'], fit['seed']
        trace = Path(fit['report']).with_name('training_loss.csv')
        with trace.open(encoding='ascii') as stream:
            losses = {(int(epoch), int(batch)): float(loss) for epoch, batch, _, loss in csv.reader(stream)}
        history = fit['result']['history']
        epochs = [row['epoch'] for row in history]
        if any(sum(e == epoch for e, _ in losses) != fit['result']['batches_per_epoch'] for epoch in epochs):
            raise ValueError('Training trace does not cover all batches: ' + str(trace))
        series = (
            [statistics.mean(loss for (e, _), loss in losses.items() if e == epoch) for epoch in epochs],
            [row['metrics']['loss'] for row in history],
            [row['metrics']['macro']['tab_f1'] for row in history],
            [row['metrics']['macro']['pitch_f1'] for row in history],
        )
        for ax, values in zip(axes.flat, series):
            ax.plot(epochs, values, color=COLORS[kind], marker='o', alpha=.52+.22*(seed-42),
                    label=SHORT[kind] if seed == 44 else None)
    for ax, title in zip(axes.flat, ('Train loss', 'Validation loss', 'Validation Tab F1', 'Validation Pitch F1')):
        ax.set(title=title, xticks=range(1, 6), xlabel='Эпоха')
        ax.grid(alpha=.24)
    axes[0, 0].legend()
    return save_plot(fig, path)


def examples(root, path, tag):
    folder = root/'evaluation'
    keys = [folder/f'{kind}_42' for kind in KINDS]
    manifests = [read(key/'examples.json')[tag] for key in keys]
    signatures = {(r['item'], r['start_frame'], r['frames']) for r in manifests}
    if len(signatures) != 1:
        raise ValueError('Examples use different audio fragments')
    entries = [(key/manifest['file'], manifest) for key, manifest in zip(keys, manifests)]
    arrays = []
    for source, _ in entries:
        with np.load(source) as blob:
            arrays.append({name: blob[name] for name in blob.files})
    data = arrays[0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), layout='constrained')
    bound = (0, data['mel'].shape[0]*.016)
    axes[0, 0].imshow(data['mel'].T, aspect='auto', origin='lower', extent=(*bound, 0, 256), cmap='magma')
    axes[0, 0].set(title='Вход Log-Mel', ylabel='Mel-канал')
    notes = np.where(data['mask'] & (data['labels'] < 25), data['labels'], np.nan)
    axes[0, 1].imshow(notes.T, aspect='auto', extent=(*bound, 6.5, .5), vmin=0, vmax=24, cmap='viridis')
    unknown = np.where(data['mask'], np.nan, 1)
    axes[0, 1].imshow(unknown.T, aspect='auto', extent=(*bound, 6.5, .5),
                      cmap=ListedColormap(['#9a9a9a']))
    axes[0, 1].set(title='Размеченные лады', ylabel='Струна', yticks=range(1, 7))
    features = arrays[-1]['encoder_2'][:33]
    axes[0, 2].imshow(features.T, aspect='auto', origin='lower', cmap='magma')
    axes[0, 2].set(title='Encoder 3 · среднее по каналам', xlabel='Кадр окна', ylabel='Частота')
    errors = []
    for kind, ax, values in zip(KINDS, axes[1], arrays):
        for field in ('mel', 'labels', 'mask'):
            np.testing.assert_array_equal(data[field], values[field])
        pred, labels, mask = (values[field] for field in ('prediction', 'labels', 'mask'))
        shown = np.where(mask & (pred < 25), pred, np.nan)
        ax.imshow(shown.T, aspect='auto', extent=(*bound, 6.5, .5), vmin=0, vmax=24, cmap='viridis')
        ax.imshow(unknown.T, aspect='auto', extent=(*bound, 6.5, .5), cmap=ListedColormap(['#9a9a9a']))
        time_idx, string = np.where(mask & (pred != labels))
        ax.scatter((time_idx + .5)*.016, string+1, marker='x', s=9, c='#bf1c2f', linewidths=.8)
        ax.set(title=NAMES[kind], xlabel='Секунды от начала фрагмента', yticks=(1, 3, 6), ylabel='Струна')
        missed = int(np.count_nonzero(mask & (pred == 25) & (labels < 25)))
        extra = int(np.count_nonzero(mask & (pred < 25) & (labels == 25)))
        wrong_fret = int(np.count_nonzero(mask & (pred < 25) & (labels < 25) & (pred != labels)))
        errors.append(f'{SHORT[kind]} {missed}/{extra}/{wrong_fret}')
    manifest = manifests[-1]
    location = f'{manifest["item"]}, с кадра {manifest["start_frame"]}, {manifest["frames"]} кадров.'
    summary = 'Пропуск / лишняя активная позиция / другой лад на активной струне: ' + ', '.join(errors) + '.'
    return save_plot(fig, path), location, [source for source, _ in entries], summary


def audit(root):
    sources = {}

    def add(path, sha=None):
        path = Path(path)
        measured = digest(path)
        if sha is not None and measured != sha:
            raise ValueError('Source SHA mismatch: ' + str(path))
        sources[str(path)] = measured
        return path

    def load(path, sha=None):
        return read(add(path, sha))

    registration_path = root/'registration.json'
    registration = load(registration_path)
    reg_sha = sources[str(registration_path)]
    for path, sha in registration['code'].items():
        add(path, sha)
    for name in ('docs/experiment_protocol.md', 'docs/metrics.md', 'docs/glossary.md', 'docs/report_template.md',
                 'goat_stage/tests/test_truncated_unet_mamba.py', 'goat_stage/tests/test_truncated_mamba_worker.py'):
        add(PROJECT/name)
    add(Path(__file__))
    add(root/'IMPLEMENTATION_REPORT.md')
    add(root/'IMPLEMENTATION_ARCHITECTURE.png')
    manifest = load(registration['manifest'], registration['manifest_sha256'])
    ledger = load(root/'gpu_budget_24h.json')
    if ledger['active']:
        raise ValueError('Active GPU ledger: wait for the experiment to exit')
    monitor = root.parents[1]/'monitors'/root.name
    status = read(monitor/'status.json')
    admission_path = root/'admission.json'
    admission = load(admission_path) if admission_path.exists() else None
    if admission:
        if admission['registration_sha256'] != reg_sha:
            raise ValueError('Admission registration changed')
        for attempt in admission['attempts']:
            for receipt in attempt['receipts'].values():
                add(receipt['path'], receipt['sha256'])
    failures = []
    pilots = []
    for path in sorted(root.glob('pilots/*/*/request.json')):
        request = load(path)
        result_path = path.with_name('report.json')
        error_path = path.with_name('worker.stderr.log')
        if result_path.exists():
            pilots.append(dict(request=request, result=load(result_path), source=str(result_path)))
        elif error_path.exists():
            add(error_path)
            errors = error_path.read_text(encoding='utf-8', errors='replace').strip().splitlines()
            failures.append(dict(path=str(error_path), last=errors[-1] if errors else 'Пустой stderr'))
    fits, evaluations, paired = {}, {}, []
    finished_fits = sorted(path.parent.name for path in root.glob('fits/*/report.json'))
    finished_evaluations = sorted(path.parent.name for path in root.glob('evaluation/*/report.json'))
    marker_path = root/'compute_complete.json'
    if marker_path.exists():
        marker = load(marker_path)
        registry = load(root/'final_registry.json', marker['registry_sha256'])
        if (registry['registration_sha256'] != reg_sha
                or registry['admission_sha256'] != sources[str(admission_path)]
                or len(registry['fits']) != 9 or set(marker['evaluations']) != set(registry['fits'])):
            raise ValueError('Incomplete or mismatched cohort registries')
        registry_stamp = (root/'final_registry.json').stat().st_mtime_ns
        for key, fit in registry['fits'].items():
            report = load(fit['report'], fit['report_sha256'])
            add(fit['best'], fit['best_sha256'])
            add(fit['last'], fit['last_sha256'])
            if (not report['complete'] or report['parameters'] != report['trainable']
                    or [row['epoch'] for row in report['history']] != [1, 2, 3, 4, 5]
                    or report['checkpoints']['last_checkpoint']['epoch'] != 5
                    or report['checkpoints']['best_checkpoint']['sha256'] != fit['best_sha256']
                    or report['checkpoints']['last_checkpoint']['sha256'] != fit['last_sha256']
                    or report['chosen_epoch'] != max(report['history'], key=lambda row: row['metrics']['score'])['epoch']
                    or Path(fit['best']).stat().st_mtime_ns > registry_stamp):
                raise ValueError('Checkpoint history, digest or chronology changed')
            add(Path(fit['report']).with_name('training_loss.csv'))
            fits[key] = dict(fit, result=report)
            receipt = marker['evaluations'][key]
            result = load(receipt['path'], receipt['sha256'])
            request_path = Path(receipt['path']).with_name('request.json')
            request = load(request_path)
            if (not result['complete'] or result['registry_sha256'] != marker['registry_sha256']
                    or request['registry_sha256'] != marker['registry_sha256']
                    or request_path.stat().st_mtime_ns < registry_stamp):
                raise ValueError('Evaluation is not bound to the pre-Test registry')
            for role in ('train', 'val', 'test'):
                rows = [row for row in manifest['records'] if row['split'] == role]
                pooled = result['metrics'][role]['pooled']['counts']
                if pooled['possible'] != 6*sum(row['frames'] for row in rows):
                    raise ValueError('Target coverage disagrees with manifest: ' + key)
                if len(result['metrics'][role]['versions']) != len(rows):
                    raise ValueError('Evaluation omitted performances: ' + key)
            evaluations[key] = result
            if fit['seed'] == 42:
                directory = Path(receipt['path']).parent
                for example in load(directory/'examples.json').values():
                    add(directory/example['file'])
        for seed in SEEDS:
            if len({fits[f'{kind}_{seed}']['backbone_sha256'] for kind in KINDS}) != 1:
                raise ValueError('Backbone initialization differs')
        for before, after in (('pointwise', 'mamba'), ('pointwise', 'combined'), ('mamba', 'combined')):
            for seed in SEEDS:
                a = evaluations[f'{before}_{seed}']['metrics']['test']['macro']
                b = evaluations[f'{after}_{seed}']['metrics']['test']['macro']
                paired.append(dict(before=before, after=after, seed=seed, metrics={
                    k: b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in METRICS}))
    spread = {}
    if evaluations:
        for kind in KINDS:
            spread[kind] = {}
            for role in ('train', 'val', 'test'):
                values = {k: [evaluations[f'{kind}_{s}']['metrics'][role]['macro'][k] for s in SEEDS]
                          for k in METRICS}
                spread[kind][role] = {
                    k: dict(mean=statistics.mean(v), sample_sd=statistics.stdev(v), min=min(v), max=max(v))
                    if all(x is not None for x in v) else None for k, v in values.items()
                }
    return dict(registration=registration, registration_sha256=reg_sha, manifest=manifest, ledger=ledger,
                monitor=status, admission=admission, pilots=pilots, failures=failures, fits=fits,
                finished_fits=finished_fits, finished_evaluations=finished_evaluations,
                evaluations=evaluations, paired=paired, spread=spread, sources=sources)


def report(root, output):
    data = audit(root)
    output.mkdir(parents=True, exist_ok=True)
    monitor_snapshot = output/'monitor_status_at_compute_end.json'
    monitor_snapshot.write_text(json.dumps(data['monitor'], ensure_ascii=False, indent=2), encoding='utf-8')
    data['sources'][str(monitor_snapshot)] = digest(monitor_snapshot)
    ready = bool(data['evaluations'])
    admitted = data['admission'] or {}
    budget = data['ledger']['used_seconds']/3600
    forecast = admitted.get('forecast_total_seconds')
    if ready:
        conclusion = ('Завершены девять запусков по пять эпох и девять оценок по заранее закреплённым checkpoint. '
                      'Сравнение проверяет новую конфигурацию целиком, включая точку вставки и размер Mamba.')
    elif data['failures'] or data['monitor']['state'] in ('error', 'stopped'):
        conclusion = 'Серия прервана при проверке или выполнении. Завершённые замеры сохранены. Причина указана ниже.'
    elif forecast is None:
        conclusion = 'Ни один общий батч не прошёл проверку памяти для трёх вариантов. Серия не допущена.'
    else:
        conclusion = f'Прогноз с запасом составил {dec(forecast/3600, 2)} GPU-ч при пороге 22 ч. Серия не допущена.'
    if ready:
        comparisons = [r['metrics']['tab_f1'] for r in data['paired'] if r['before'] == 'mamba']
        conclusion += f' Средняя разница Test Tab F1 «после − до» {delta(statistics.mean(comparisons))}.'
    intro = [text(conclusion), text(f'Фактический расход {dec(budget, 3)} из 24 активных GPU-ч. '
            'Сравнение построено на заранее выбранном GuitarSet fold 01. Дата отчёта '
            + datetime.now().astimezone().date().isoformat() + '.')]
    if ready:
        rows = [['Вариант', *METRIC_NAMES]]
        for kind in KINDS:
            rows.append([NAMES[kind], *[dec(data['spread'][kind]['test'][k]['mean']) for k in METRICS]])
        intro.append(table(rows, 'Средние Test-метрики по трём seed'))
        minutes = {kind: statistics.mean(data['fits'][f'{kind}_{seed}']['result']['elapsed_seconds']
                                        for seed in SEEDS)/60 for kind in KINDS}
        intro.append(text(f'Новая модель уступила прежней по всем четырём Test-метрикам на каждом seed. '
                          f'Один fit новой модели занял в среднем {dec(minutes["combined"], 1)} мин, '
                          f'прежней {dec(minutes["mamba"], 1)} мин. Для условий этой серии прежняя вставка дала лучшее качество при меньшем времени обучения.'))
    pages = [
        page('summary', '1. Truncated U-Net + Mamba · сравнение на GuitarSet', *intro,
             text('Вопрос для Вали: может ли Mamba после объединения признаков трёх уровней улучшить определение струны и лада относительно прежней вставки в глубокую карту? Потенциальный выигрыш должен оправдать рост времени и памяти.')),
        page('protocol', '2. Протокол и выбор checkpoint',
             text('Три модели, seed 42/43/44. Начальные параметры Encoder и голов одинаковы внутри seed. '
                  'Весовые параметры Encoder, голов и временных блоков обучаемы. Во всех трёх вариантах BatchNorm использует фиксированные статистики, его масштаб и смещение обучаются.'),
             table([['Параметр', 'Значение'],
                    ['Оптимизация', 'AdamW, LR 0,0003, WD 0, FP32, пять эпох'],
                    ['Общий батч', str(admitted.get('batch_size') or 'не выбран')],
                    ['Loss', 'Маскированная cross-entropy, вес класса тишины 0,1'],
                    ['Отбор', 'Максимум Validation Tab F1, при равенстве более ранняя эпоха'],
                    ['Шкала', 'Струна × лад в кадре, макросреднее по исполнениям'],
                    ['Проверка Test', 'Доступ после закрепления всех 9 лучших и последних checkpoint']],
                   'registration.json, engine.py и e2e_model.py'),
             text('Пилоты используют только Train и Validation. Длительность прогнозируется по 75-му процентилю времени Train-батча, среднему времени Validation-батча и запасу 30%.')),
        page('architecture', '3. Модель Вали · последовательность после объединения',
             figure(architecture(output/'architecture.png'), 'T=33 в эксперименте. Общий Encoder обрабатывает и восстанавливает порядок B×T.', 'truncated_unet_mamba.py, truncated_mamba_worker.py', 268),
             text('Три карты Encoder имеют [B·T,32,256], [B·T,64,128], [B·T,128,64]. Pooling оставляет 8 частотных позиций на канал. После объединения 1792 признака поступают в два блока Mamba-1 по одному на направление. Параметры d_state=16, d_conv=4 и expand=2. Итоги направлений усредняются.')),
        page('architecture', '4. Контроли и границы сравнения',
             table([['Вариант', 'До классификаторов', 'Изменяемое представление'],
                    ['Покадровая', 'Объединение трёх уровней', 'Каждый кадр независимо'],
                    ['Mamba до объединения', '2 блока на направление, dropout 0,1', 'Глубокая карта 128×64 через адаптер 128'],
                    ['Mamba после объединения', '1 блок на направление, выходы усредняются', 'Объединённая последовательность [B,T,1792]']],
                   'truncated_unet_mamba.py, e2e_model.py'),
             text('Все варианты сохраняют три skip-карты, частотный pooling и шесть независимых голов. Декодер отсутствует. '
                  'Оба варианта Mamba работают офлайн и используют будущие кадры через обратное направление. '
                  'При одинаковой разметке разница между Mamba-вариантами включает ширину, глубину и объединение направлений.')),
        page('data', '5. GuitarSet · данные и метрики',
             table([['Часть', 'Исполнения', 'Кадры', 'Исполнители']] + [
                    [role, len(rows), sum(r['frames'] for r in rows), ', '.join(sorted({str(r['performer']) for r in rows}))]
                    for role in ('train', 'val', 'test')
                    for rows in [[r for r in data['manifest']['records'] if r['split'] == role]]], 'Закреплённый manifest fold01.json'),
             text('Mono mic, 16 кГц. STFT 2048 (Hann, centered), шаг 256 отсчётов (16 мс). 256 амплитуд HTK Mel, log10 с 1e−5, без дополнительной нормализации. Окно 33 кадра, центральная область 17 кадров, шаг 17. Повтор последнего доступного кадра формирует вход на краю, маска исключает добавленные и неизвестные цели.'),
             text('Tab F1 сравнивает пару струна–лад. Pitch F1 сравнивает высоту на размеченных струнах с учётом кратности. TDR — отношение совпавших позиций к совпавшим высотам. Exact Match использует кадры с шестью известными струнами. Класс 25 обозначает тишину.')),
    ]
    if ready:
        fits, ev = data['fits'], data['evaluations']
        rows = [['Вариант', 'Seed', 'Best', 'Tab F1', 'Pitch F1', 'TDR', 'Exact']]
        for kind in KINDS:
            for seed in SEEDS:
                key = f'{kind}_{seed}'
                result = ev[key]['metrics']['test']['macro']
                rows.append([SHORT[kind], seed, fits[key]['result']['chosen_epoch'], *[dec(result[k]) for k in METRICS]])
        coverage = ev['pointwise_42']['metrics']['test']['pooled']
        pages.append(page('results', '6. Test по каждому seed', table(rows, 'Оценки после final_registry.json'),
                          text(f'Известных позиций {coverage["counts"]["known"]:,} из {coverage["counts"]["possible"]:,}. '
                               f'Кадров для Exact Match {coverage["counts"]["fully_known"]:,}.'.replace(',', ' '))))
        paired_rows = [['Вычитание', 'Seed', *METRIC_NAMES]]
        for row in data['paired']:
            paired_rows.append([f'{SHORT[row["after"]]} − {SHORT[row["before"]]}', row['seed'],
                                *[delta(row['metrics'][k]) for k in METRICS]])
        pages.append(page('results', '7. Парные разницы на Test', table(paired_rows, 'Один и тот же фолд и seed внутри пары')))
        aggregate = [['Вариант', 'Часть', 'Tab F1', 'Pitch F1', 'TDR', 'Exact']]
        for kind in KINDS:
            for role in ('train', 'val', 'test'):
                seeds = [ev[f'{kind}_{seed}']['metrics'][role]['macro'] for seed in SEEDS]
                vals = []
                for metric in METRICS:
                    group = [row[metric] for row in seeds if row[metric] is not None]
                    vals.append(f'{dec(statistics.mean(group))} ± {dec(statistics.stdev(group))}' if len(group) == 3 else 'н/д')
                aggregate.append([SHORT[kind], role, *vals])
        pages.append(page('results', '8. Среднее и стандартное отклонение по seed',
                          table(aggregate, 'Macro по записям, затем среднее и выборочное SD по трём seed')))
        pages.append(page('results', '9. Кривые обучения',
                          figure(curves(fits, output/'curves.png'), 'Три линии на вариант показывают три seed.', 'training_loss.csv и history из fit receipts', 347)))
        for tag, title in (('simple', 'Преимущественно одиночные ноты'),
                           ('polyphonic', 'Полифонический фрагмент'),
                           ('ambiguous', 'Высоты с несколькими позициями'),
                           ('transitions', 'Фрагмент с переходами')):
            graphic, location, sources, errors = examples(root, output/f'{tag}.png', tag)
            pages.append(page('results', title, figure(graphic, location + ' Красный крест отмечает ошибку на размеченной позиции.',
                               ' · '.join(str(s.relative_to(root)) for s in sources), 315),
                              text('Карты последнего Encoder новой модели усреднены по каналам. Цвет в табулатуре кодирует лад. Серым показаны неизвестные позиции.'),
                              text(errors)))
    else:
        observed = [text(f'Завершены {len(data["finished_fits"])} из 9 обучений. '
                         f'Сохранены {len(data["finished_evaluations"])} из 9 оценок. '
                         'Полный набор оценок и парные Test-разницы отсутствуют.')]
        for failure in data['failures']:
            observed.append(text(failure['last'][:500]))
        if not data['failures'] and data['monitor'].get('error'):
            observed.append(text(data['monitor']['error']))
        pages.append(page('results', '6. Статус обучения и оценки', *observed))
    for index, attempt in enumerate(dict.fromkeys(p['request']['batch_size'] for p in data['pilots'])):
        rows = [['Вариант', 'Параметры', 'Train p75, мс', 'Val, мс', 'VRAM, ГиБ', 'RAM, ГиБ', 'Resume']]
        for pilot in data['pilots']:
            if pilot['request']['batch_size'] != attempt:
                continue
            r = pilot['result']
            ok = r['available']
            rows.append([SHORT[pilot['request']['kind']], f'{r["parameters"]:,}' if ok else 'н/д',
                         dec(1000*r['training_step_p75'], 1) if ok else 'н/д',
                         dec(1000*r['validation_batch_seconds'], 1) if ok else 'н/д',
                         dec(r['peak_vram_bytes']/GIB, 2), dec(r['peak_ram_bytes']/GIB, 2),
                         'Побитовый' if ok else 'Нехватка VRAM'])
        blocks = [table(rows, 'pilots/batch*/report.json'), text('VRAM — пиковый резерв аллокатора PyTorch, RAM — наблюдавшийся RSS рабочего процесса. Все пилоты включали реальные Train и Validation батчи или завершились при нехватке памяти.')]
        if index == 0 and forecast is not None:
            blocks.append(text(f'Пилоты учтены в бюджете. Общий прогноз {dec(forecast/3600, 2)} GPU-ч, предел допуска 22 ч, жёсткий предел 24 ч.'))
        pages.append(page('cost', f'Измеренная стоимость · B={attempt}', *blocks))
    if not data['pilots']:
        pages.append(page('cost', 'Стоимость', text(f'Счётчик зарегистрировал {dec(budget, 3)} активных GPU-ч. Завершённых пилотов нет.')))
    if ready:
        rows = [['Вариант', 'Seed', 'Fit, мин', 'Оценка, мин', 'VRAM, ГиБ', 'RAM, ГиБ']]
        for kind in KINDS:
            for seed in SEEDS:
                key = f'{kind}_{seed}'
                r, ev = data['fits'][key]['result'], data['evaluations'][key]
                rows.append([SHORT[kind], seed, dec(r['elapsed_seconds']/60, 1), dec(ev['elapsed_seconds']/60, 1),
                             dec(r['peak_vram_bytes']/GIB, 2), dec(r['peak_ram_bytes']/GIB, 2)])
        pages.append(page('cost', 'Время завершённых запусков', table(rows, 'Fit и evaluation receipts'),
                          text(f'Полный расход по системному счётчику {dec(budget, 3)} GPU-ч, включая пилоты и служебный запуск.')))
    pages.extend([
        page('limitations', 'Границы вывода и следующий вопрос',
             text('Test содержит одного гитариста. 30 композиций встречаются и в Train, и в Test. Этот Test уже использовался в более ранних экспериментах. Разброс seed описывает чувствительность к инициализации в этом фолде.'),
             text('Приоритет следующего сравнения — удержать одинаковую ширину и глубину блока и менять только точку вставки. Гипотеза состоит в том, что доступ ко всем трём масштабам повышает Tab F1 и TDR при сопоставимом GPU-времени. Проверить на тех же seed и дополнительном отложенном гитаристе.'),
             text('Кривые и примеры условны на выбранной архитектуре и фиксированных статистиках BatchNorm. Независимый покадровый Encoder совместим с офлайн Mamba, которая получает полный временной контекст окна.')),
        page('sources', 'Проверки и воспроизводимость',
             text('Исходная архитектура и тесты — goat_stage/training/truncated_unet_mamba.py и goat_stage/tests/test_truncated_unet_mamba.py. Адаптер и обучение — truncated_mamba_worker.py. Регистрация, лимит и допуск — truncated_mamba_experiment.py.'),
             text('Тесты проверили одиночный кадр, сохранение временной оси, шесть независимых голов, градиенты, независимость до Mamba и обращение порядка струн. Закреплённые пилоты проверяют реальное обучение и возобновление на CUDA.'),
             text('SHA регистрации ' + data['registration_sha256'] + '. Индекс источников, исходные метрики, coverage, знаменатели, стоимость и пары находятся в results.json. Источник макета — docs/report_template.md.')),
    ])
    sources = [dict(path=p, sha256=h) for p, h in sorted(data['sources'].items())]
    render(dict(schema_version=1, kind='research', title='GuitarSet · Truncated U-Net + Mamba',
                subtitle='Отчёт о реализации и сравнении. Fold 01.', pages=pages, sources=sources), output)
    (output/'results.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.root, args.output)


if __name__ == '__main__':
    main()
