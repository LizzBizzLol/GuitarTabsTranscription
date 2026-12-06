"""Audit and render the GuitarSet Mamba width and scale study."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from goat_stage.common import PROJECT, digest, read
from reporting.common import render
from .truncated_mamba_report import dec, delta, figure, page, save_plot, table, text
from .width_scales_protocol import EPOCHS, FITS, FOLDS, ROLES, SCALES, SEEDS, WIDTHS, batch_counts, fit_key

VARIANTS = [(width, scale) for width in WIDTHS for scale in SCALES]
NAMES = {(width, scale): f'{width} · ' + ('все уровни' if scale == 'all' else 'глубокий')
         for width, scale in VARIANTS}
SHORT = {(width, scale): f'{width} ' + ('все' if scale == 'all' else 'глуб.') for width, scale in VARIANTS}
COLORS = dict(zip(VARIANTS, ('#225789', '#0f856c', '#9d3b33', '#75468e')))
METRIC = dict(tab_f1='Tab F1', pitch_f1='Pitch F1', tdr='TDR', exact_match='Exact Match')
CONTRASTS = (
    ('scales128', 'Все − глубокий · 128', (128, 'all'), (128, 'deep')),
    ('scales1792', 'Все − глубокий · 1792', (1792, 'all'), (1792, 'deep')),
    ('widthAll', '128 − 1792 · все', (128, 'all'), (1792, 'all')),
    ('widthDeep', '128 − 1792 · глубокий', (128, 'deep'), (1792, 'deep')),
)
GIB = 2**30
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 13, 'axes.labelsize': 13})


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return dict(n=0, mean=None, sd=None, min=None, max=None)
    return dict(n=len(values), mean=statistics.mean(values),
                sd=statistics.stdev(values) if len(values) > 1 else None, min=min(values), max=max(values))


def difference(a, b):
    return a-b if a is not None and b is not None else None


def loss_series(path, batches):
    observed = {}
    with path.open(encoding='ascii') as stream:
        for epoch, batch, _, value in csv.reader(stream):
            observed[int(epoch), int(batch)] = float(value)
    result = []
    for epoch in range(1, EPOCHS+1):
        rows = [value for (e, _), value in observed.items() if e == epoch]
        if len(rows) != batches:
            raise ValueError('Incomplete epoch trace: ' + str(path))
        result.append(statistics.mean(rows))
    return result


def audit(root):
    sources = {}

    def add(path, expected=None):
        path = Path(path)
        observed = digest(path)
        if expected is not None and observed != expected:
            raise ValueError('Source changed: ' + str(path))
        sources[str(path)] = observed
        return path

    def load(path, expected=None):
        return read(add(path, expected))

    registration_path = add(root/'registration.json')
    registration = read(registration_path)
    reg_sha = sources[str(registration_path)]
    for path, sha in registration['code'].items():
        add(path, sha)
    for path, sha in registration.get('pilot_sources', {}).items():
        add(path, sha)
    for name in ('docs/report_template.md', 'docs/metrics.md', 'docs/glossary.md',
                 'goat_stage/tests/test_width_scales_model.py'):
        add(PROJECT/name)
    add(Path(__file__))
    ledger = load(root/registration.get('ledger_file', 'gpu_budget_36h.json'))
    if ledger['limit_seconds'] != registration['budget']['hard_seconds']:
        raise ValueError('Ledger budget differs from the registration')
    if ledger['active']:
        raise ValueError('GPU ledger is still active')
    status = read(root.parents[1]/'monitors'/registration['id']/'status.json')
    if status['state'] in ('running', 'waiting'):
        raise ValueError('Wait for terminal status')
    manifests = {key: load(ref['path'], ref['sha256']) for key, ref in registration['manifests'].items()}
    gate_path = root/'admission.json'
    wide_path = root/'wide_admission.json'
    gate = load(gate_path) if gate_path.exists() else None
    wide = load(wide_path) if wide_path.exists() else None
    if gate:
        if gate['registration_sha256'] != reg_sha:
            raise ValueError('Admission checksum changed')
        for attempt in gate['attempts']:
            for pilot in attempt['receipts'].values():
                add(pilot['path'], pilot['sha256'])
    if wide and wide['admission_sha256'] != sources[str(gate_path)]:
        raise ValueError('Full-width admission checksum changed')
    pilot_paths = set(root.glob('pilots/*/*/report.json'))
    if gate:
        pilot_paths.update(Path(receipt['path']) for attempt in gate['attempts']
                           for receipt in attempt['receipts'].values())
    pilots = []
    for path in sorted(pilot_paths):
        request = load(path.with_name('request.json'))
        pilots.append(dict(request=request, result=load(path)))
    expected = {fit_key(*item) for item in FITS}
    if set(registration['fits']) != expected:
        raise ValueError('Unexpected registered fit list')
    registry_path = root/'final_registry.json'
    registry = load(registry_path) if registry_path.exists() else None
    if registry and (set(registry['fits']) != expected or registry['registration_sha256'] != reg_sha
                     or registry['admission_sha256'] != sources[str(gate_path)]
                     or registry['wide_admission_sha256'] != sources[str(wide_path)]):
        raise ValueError('Incomplete or invalid pre-Test registry')
    registry_sha = sources.get(str(registry_path))
    registry_time = registry_path.stat().st_mtime_ns if registry else None
    fits, evaluations, incomplete = {}, {}, []
    for item in FITS:
        fold, width, scale, seed = item
        key = fit_key(*item)
        folder = root/'fits'/key
        path = folder/'report.json'
        if path.exists():
            result = load(path, registry['fits'][key]['report_sha256'] if registry else None)
            history = result['history']
            best = max(history, key=lambda row: row['metrics']['score'])
            init = load(folder/'initialization.json')
            fit_request = load(folder/'request.json')
            if (not result['complete'] or result['parameters'] != result['trainable']
                    or [r['epoch'] for r in history] != list(range(1, EPOCHS+1))
                    or result['chosen_epoch'] != best['epoch']
                    or fit_request['registration_sha256'] != reg_sha
                    or fit_request['batch_size'] != gate['batch_size']
                    or fit_request['fit_id'] != key or fit_request['mode'] != 'fit'):
                raise ValueError('Incomplete optimizer or validation history: ' + key)
            batches = batch_counts(manifests[str(fold)]['records'], gate['batch_size'])['train']
            if result['batches_per_epoch'] != batches:
                raise ValueError('Fit batch count differs from fold manifest: ' + key)
            for store, expected_epoch in (('best', best['epoch']), ('last', EPOCHS)):
                checkpoint = result['checkpoints'][store+'_checkpoint']
                file = add(folder/(store+'_checkpoint.pt'), checkpoint['sha256'])
                if (checkpoint['epoch'] != expected_epoch
                        or checkpoint['step'] != history[expected_epoch-1]['global_step']
                        or registry and (file.stat().st_mtime_ns > registry_time
                                         or checkpoint['sha256'] != registry['fits'][key][store+'_sha256'])):
                    raise ValueError('Wrong checkpoint epoch, step or chronology: ' + key)
            loss = loss_series(add(folder/'training_loss.csv'), batches)
            fits[key] = dict(fold=fold, width=width, scale=scale, seed=seed, result=result,
                             train_loss=loss, initialization=init)
        elif (folder/'request.json').exists():
            incomplete.append(key)
        ev_path = root/'evaluation'/key/'report.json'
        if ev_path.exists():
            if not registry:
                raise ValueError('Test evaluation without sealed cohort')
            request_path = ev_path.with_name('request.json')
            request = load(request_path)
            ev = load(ev_path)
            if (request_path.stat().st_mtime_ns < registry_time
                    or request['mode'] != 'evaluate'
                    or request['fit_id'] != key
                    or request['registry_sha256'] != registry_sha
                    or ev['registry_sha256'] != registry_sha or not ev['complete']):
                raise ValueError('Test evaluation not bound to prior registry: ' + key)
            for role in ROLES:
                expected_frames = sum(row['frames'] for row in manifests[str(fold)]['records'] if row['split'] == role)
                if ev['metrics'][role]['pooled']['counts']['possible'] != 6*expected_frames:
                    raise ValueError('Invalid evaluation denominator: ' + key)
            evaluations[key] = ev
            if seed == 42:
                for example in load(ev_path.with_name('examples.json')).values():
                    add(ev_path.with_name(example['file']))
    if registry:
        if set(fits) != expected:
            raise ValueError('Pre-Test registry missing fitted runs')
        for fold in FOLDS:
            for seed in SEEDS:
                init = [fits[fit_key(fold, w, s, seed)]['initialization'] for w, s in VARIANTS]
                if len({row['backbone_sha256'] for row in init}) != 1:
                    raise ValueError('Paired backbone initialization mismatch')
                if any(init[i]['model_sha256'] != init[i+1]['model_sha256'] for i in (0, 2)):
                    raise ValueError('Same-width initialization mismatch')
    marker_path = root/'compute_complete.json'
    done = marker_path.exists()
    if done:
        marker = load(marker_path)
        if marker['registry_sha256'] != registry_sha or set(marker['evaluations']) != expected or set(evaluations) != expected:
            raise ValueError('Incomplete compute completion receipt')
        for ref in marker['evaluations'].values():
            add(ref['path'], ref['sha256'])
    error = status.get('error')
    if error and ledger.get('stage'):
        stderr = root/ledger['stage']/'worker.stderr.log'
        if stderr.exists():
            lines = add(stderr).read_text(encoding='utf-8', errors='replace').strip().splitlines()
            if lines:
                error += '\n' + lines[-1]
    return dict(registration=registration, registration_sha256=reg_sha, ledger=ledger, status=status,
                manifests=manifests, initial_admission=gate, wide_admission=wide, pilots=pilots,
                fits=fits, evaluations=evaluations, incomplete=incomplete, sources=sources,
                compute_complete=done, error=error)


def summarize(data, role):
    evaluations = data['evaluations']
    if not data['compute_complete']:
        return {}
    def values(fold, width, scale, seed):
        return evaluations[fit_key(fold, width, scale, seed)]['metrics'][role]['macro']
    pairs = {}
    for key, title, a, b in CONTRASTS:
        rows = {str(fold): {
            str(seed): {k: difference(values(fold, *a, seed)[k], values(fold, *b, seed)[k]) for k in METRIC}
            for seed in SEEDS} for fold in FOLDS}
        means = {fold: {k: stats([v[k] for v in seeds.values()])['mean'] for k in METRIC}
                 for fold, seeds in rows.items()}
        pairs[key] = dict(title=title, seeds=rows, folds=means,
                          overall={k: stats([means[fold][k] for fold in means]) for k in METRIC})
    variants = {}
    for variant in VARIANTS:
        folds = {str(fold): {k: stats([values(fold, *variant, seed)[k] for seed in SEEDS]) for k in METRIC}
                 for fold in FOLDS}
        variants[f'w{variant[0]}_{variant[1]}'] = dict(label=NAMES[variant], folds=folds,
            overall={k: stats([m[k]['mean'] for m in folds.values()]) for k in METRIC})
    return dict(pairs=pairs, variants=variants)


def diagram(path):
    fig, ax = plt.subplots(figsize=(11, 4.1))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    nodes = (
        (.11, .75, 'Log-Mel\n[B,T,1,256]', '#dbe9f6'),
        (.37, .75, 'Общий Encoder\nи 3 × pooling', '#e0f0ed'),
        (.64, .75, 'Полный вектор h\n[B,T,1792]', '#e0f0ed'),
        (.88, .75, 'h + поправка\n6 голов', '#dbe9f6'),
        (.30, .27, 'Вход Mamba\nвсе / глубокий', '#eee3f5'),
        (.58, .27, 'Два направления\n128 или 1792', '#eee3f5'),
        (.86, .27, 'Среднее направлений\n[B,T,1792] на выходе', '#eee3f5'),
    )
    for x, y, label, color in nodes:
        ax.text(x, y, label, ha='center', va='center', fontsize=13.2,
                bbox=dict(boxstyle='round,pad=.52', facecolor=color, edgecolor='#96acbf'))
    def arrow(a, b, **opts):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', color='#365271', lw=1.5, **opts))
    arrow((.20,.75),(.26,.75))
    arrow((.48,.75),(.54,.75))
    arrow((.74,.75),(.81,.75))
    arrow((.59,.64),(.33,.39), connectionstyle='angle3,angleA=-90,angleB=0')
    arrow((.40,.27),(.47,.27))
    arrow((.70,.27),(.74,.27))
    arrow((.87,.40),(.87,.63))
    return save_plot(fig, path)


def curves(data, width, output):
    selected = [fit for fit in data['fits'].values() if fit['width'] == width]
    if not selected:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.3), layout='constrained')
    series = [
        lambda fit: fit['train_loss'],
        lambda fit: [row['metrics']['loss'] for row in fit['result']['history']],
        lambda fit: [row['metrics']['macro']['tab_f1'] for row in fit['result']['history']],
        lambda fit: [row['metrics']['macro']['pitch_f1'] for row in fit['result']['history']],
    ]
    for scale in SCALES:
        subset = [fit for fit in selected if fit['scale'] == scale]
        if not subset:
            continue
        for ax, pick in zip(axes.flat, series):
            values = np.asarray([pick(fit) for fit in subset])
            mean = np.nanmean(values, axis=0)
            ax.plot(range(1, EPOCHS+1), mean, color=COLORS[width, scale], marker='o',
                    label=SHORT[width, scale])
            ax.fill_between(range(1, EPOCHS+1), np.nanmin(values, axis=0),
                            np.nanmax(values, axis=0), color=COLORS[width, scale], alpha=.13)
    for ax, label in zip(axes.flat, ('Train loss','Validation loss','Validation Tab F1','Validation Pitch F1')):
        ax.set(title=label, xlabel='Эпоха', xticks=range(1, EPOCHS+1))
        ax.grid(alpha=.22)
    axes[0,0].legend()
    return save_plot(fig, output)


def examples(root, fold, tag, output):
    records, arrays = [], []
    for variant in VARIANTS:
        folder = root/'evaluation'/fit_key(fold, *variant, 42)
        record = read(folder/'examples.json')[tag]
        with np.load(folder/record['file']) as blob:
            arrays.append({key: blob[key] for key in blob.files})
        records.append(record)
    if len({(row['item'], row['start_frame'], row['frames']) for row in records}) != 1:
        raise ValueError('Prediction examples use different fragments')
    base = arrays[0]
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.9), layout='constrained')
    duration = records[0]['frames'] * .016
    axes[0, 0].imshow(base['mel'].T, origin='lower', aspect='auto', extent=(0, duration, 0, 256), cmap='magma')
    axes[0, 0].set(title='Log-Mel', ylabel='Mel-канал')
    unknown = np.where(base['mask'], np.nan, 1.)
    def tabs(ax, active, color):
        notes = np.where(base['mask'] & (active < 25), active, np.nan)
        ax.imshow(notes.T, aspect='auto', vmin=0, vmax=24, cmap=color, extent=(0,duration,6.5,.5))
        ax.imshow(unknown.T, aspect='auto', cmap=ListedColormap(['#969696']), extent=(0,duration,6.5,.5))
        ax.set(yticks=(1,3,6), ylabel='Струна')
    tabs(axes[0,1], base['labels'], 'viridis')
    axes[0,1].set_title('Размеченные лады')
    errors = []
    for ax, variant, data in zip(axes[1:].flat, VARIANTS, arrays):
        for field in ('mel','labels','mask'):
            np.testing.assert_array_equal(data[field], base[field])
        pred = data['prediction']
        tabs(ax, pred, 'viridis')
        frame, string = np.where(base['mask'] & (pred != base['labels']))
        ax.scatter((frame+.5)*.016, string+1, marker='x', s=14, color='#d12738')
        ax.set_title(NAMES[variant])
        errors.append(str(len(frame)))
    for ax in axes[-1]:
        ax.set_xlabel('Секунды от начала фрагмента')
    first = records[0]
    caption = (f'Fold {fold:02d}, {first["item"]}, кадр {first["start_frame"]}. '
               'Красные кресты отмечают ошибки, серый фон отмечает неизвестные метки. '
               f'Ошибки по порядку панелей {" / ".join(errors)}.')
    return save_plot(fig, output), caption

def build(root, output):
    data = audit(root)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output/'monitor_at_compute_end.json'
    snapshot.write_text(json.dumps(data['status'], ensure_ascii=False, indent=2), encoding='utf-8')
    data['sources'][str(snapshot)] = digest(snapshot)
    data['summary'] = {role: summarize(data, role) for role in ROLES}
    finished = data['compute_complete']
    gate = data['initial_admission'] or {}
    wide = data['wide_admission'] or {}
    test = data['summary']['test']
    used = data['ledger']['used_seconds']/3600
    limit = data['registration']['budget']['hard_seconds']//3600
    threshold = data['registration']['budget']['admission_seconds']//3600
    interpretation = []
    intro = [text(f'Завершены {len(data["fits"])} из 60 обучений и {len(data["evaluations"])} из 60 оценок. '
                  f'Расход {dec(used, 3)} из {limit} активных GPU-часов. Дата отчёта '
                  + datetime.now().astimezone().date().isoformat() + '.')]
    if data['registration'].get('carried_gpu_seconds'):
        carried = data['registration']['carried_gpu_seconds']/60
        intro.append(text(f'Расход первых четырёх пилотов включён в бюджет и составил {dec(carried, 2)} GPU-минуты.'))
    if finished:
        rows = [['Вариант', *METRIC.values()]] + [
            [row['label'], *[dec(row['overall'][k]['mean']) for k in METRIC]] for row in test['variants'].values()]
        intro.append(table(rows, 'Test, сначала среднее по seed, затем по пяти отложенным гитаристам'))
        scales = [test['pairs'][key]['overall']['tab_f1']['mean'] for key in ('scales128', 'scales1792')]
        widths = [test['pairs'][key]['overall']['tab_f1']['mean'] for key in ('widthAll', 'widthDeep')]
        intro.append(text(f'Средние разницы Test Tab F1 при добавлении ранних уровней составили {delta(scales[0])} '
                          f'для ширины 128 и {delta(scales[1])} для 1792. Разницы компактной и полной моделей составили '
                          f'{delta(widths[0])} со всеми уровнями и {delta(widths[1])} только с глубоким.'))
        minutes = {width: statistics.mean(fit['result']['elapsed_seconds']/60
                                          for fit in data['fits'].values() if fit['width'] == width)
                   for width in WIDTHS}
        winning_folds = {
            key: sum(row['tab_f1'] < 0 for row in test['pairs'][key]['folds'].values())
            for key in ('scales128', 'scales1792', 'widthDeep')
        }
        interpretation.append(text(
            f'Добавление ранних уровней снижало Tab F1 на {winning_folds["scales128"]} из пяти фолдов при 128 '
            f'и на {winning_folds["scales1792"]} из пяти при 1792. С глубокими признаками Mamba ширины 1792 '
            f'опередила 128 на {winning_folds["widthDeep"]} из пяти фолдов. '
            f'Среднее время обучения выросло с {dec(minutes[128],1)} до {dec(minutes[1792],1)} минут.'
        ))
        historical = root.parent/'truncated_mamba_20261129/final_report_v1/results.json'
        if historical.exists():
            previous = read(historical)['spread']['mamba']['test']['tab_f1']['mean']
            current = test['variants']['w1792_deep']['folds']['1']['tab_f1']['mean']
            data['sources'][str(historical)] = digest(historical)
            data['historical_fold01'] = dict(source=str(historical), legacy_tab_f1=previous, current_deep1792_tab_f1=current)
            interpretation.append(text(
                f'На fold 01 прежняя вставка Mamba в глубокую карту дала {dec(previous)}, а текущий вариант '
                f'1792 с глубокими признаками дал {dec(current)}. Прежняя конфигурация служит ориентиром. '
                'Между опытами различаются точка вставки, глубина блока и способ объединения признаков.'
            ))
    elif data['error']:
        intro.append(text(data['error'].splitlines()[-1][:480]))
    elif wide and not wide['admitted']:
        intro.append(text(f'Оценка оставшегося этапа вышла за порог допуска {threshold} часа. Результаты компактной серии сохранены.'))
    elif not gate.get('admitted') and gate.get('forecast_total_seconds') is not None:
        intro.append(text(f'Базовая оценка оставшихся обучений и оценок {dec(gate["estimated_remaining_seconds"]/3600, 2)} GPU-ч. '
                          f'С учётом пилотов и запаса прогноз составил {dec(gate["forecast_total_seconds"]/3600, 2)} GPU-ч '
                          f'при пороге {threshold} часа. Основная серия не допущена.'))
    elif gate and not gate['admitted']:
        intro.append(text('Все четыре варианта не поместились на одном общем размере батча.'))
    pages = [
        page('summary', 'GuitarSet · ширина и признаки Mamba', *intro),
        page('protocol', 'Протокол пяти фолдов',
             table([['Параметр','Значение'], ['Варианты','128 и 1792 × все уровни и глубокий'],
                    ['Seed','42, 43 и 44. Начальные Encoder и головы совпадают внутри seed'],
                    ['Общий батч',gate.get('batch_size') or 'не выбран'],
                    ['Оптимизация','AdamW, LR 0,0003, WD 0, FP32, 5 эпох'],
                    ['Выбор checkpoint','Максимум Validation Tab F1, при равенстве ранняя эпоха'],
                    ['Test','После проверки SHA и закрепления всех 60 обучений'],
                    ['Порог допуска',f'Расход + 1,3 × прогноз оставшегося объёма ≤ {threshold} GPU-ч']],
                   'registration.json и admission.json'),
             text('Обучение с нуля. Параметры Encoder, временной ветви и голов обучаются. '
                  'Статистики BatchNorm фиксированы, её аффинные параметры обучаемы. '
                  'Маскированная cross-entropy использует вес тишины 0,1.')),
        page('architecture','Четыре варианта одного Encoder',
             figure(diagram(output/'architecture.png'),
                    'Формы показаны для общего Encoder и остаточного пути. На выходе модели [B,T,6,26].',
                    'width_scales_model.py', 305),
             text('Признаки после pooling имеют 256, 512 и 1024 координаты. В ветви глубокого уровня первые 768 '
                  'координат зануляются перед Mamba. В варианте 128 используются линейные проекции в обе стороны, '
                  'вариант 1792 принимает вектор напрямую. По одному Mamba-1 блоку на направление, d_state=16, d_conv=4, expand=2.')),
    ]
    folds = [['Fold','Train записей','Validation','Test','Test-гитарист','Композиции общие']]
    for fold, manifest in data['manifests'].items():
        folds.append([fold, *[sum(r['split'] == role for r in manifest['records']) for role in ROLES],
                      manifest['test_performer'], len(manifest['composition_overlap'])])
    pages.append(page('data','Данные и маски', table(folds,'Закреплённые манифесты GuitarSet'),
                      text('Mono mic, 16 кГц, STFT 2048 с Hann, 256 HTK Mel в log10, шаг 256 отсчётов (16 мс). '
                           'Контекст 33 кадра, 17 центральных целей и шаг 17. Паддинг на входе повторяет крайний кадр. '
                           'Паддинг целей и неизвестные позиции исключаются маской. Метки GuitarSet идут от струны 1 к 6.'),
                      text('Tab F1 сопоставляет позиции струна–лад. Pitch F1 сопоставляет высоты по кадрам с учётом кратности. '
                           'TDR делит совпавшие позиции на совпавшие высоты. Exact Match требует совпадения всех шести известных струн. '
                           'Значение с нулевым знаменателем обозначено как н/д.')))
    if finished:
        rows = [['Контраст', 'Fold', *METRIC.values()]]
        for comparison in test['pairs'].values():
            for fold, metrics in comparison['folds'].items():
                rows.append([comparison['title'], fold, *[delta(metrics[k]) for k in METRIC]])
        for start in (1, 11):
            pages.append(page('results','Test · парные разницы по гитаристам',
                              table([rows[0], *rows[start:start+10]], 'Разница внутри seed, затем среднее по seed')))
        for fold in FOLDS:
            rows = [['Контраст','Seed',*METRIC.values()]]
            for item in test['pairs'].values():
                for seed, metrics in item['seeds'][str(fold)].items():
                    rows.append([item['title'], seed, *[delta(metrics[k]) for k in METRIC]])
            pages.append(page('results',f'Fold {fold:02d} · парные разницы по seed',
                              table(rows,'Test Macro по исполнениям')))
        counts = [['Fold','Известные позиции','Все позиции','Покрытие','Кадры для Exact']]
        for fold in FOLDS:
            pooled = data['evaluations'][fit_key(fold,128,'all',42)]['metrics']['test']['pooled']
            c = pooled['counts']
            counts.append([f'{fold:02d}',c['known'],c['possible'],dec(pooled['coverage']*100,3)+'%',c['fully_known']])
        pages.append(page('results','Покрытие Test',
                          table(counts,'Деноминаторы по фолдам. Числители и метрики отдельных запусков в results.json.'),
                          text('Train, Validation и Test для всех запусков, лучшая эпоха, разброс по seed и фолдам, '
                               'а также числители и знаменатели каждой метрики доступны в JSON.')))
    elif len(data['fits']) == 0:
        pages.append(page('results','Статус оценок',
                          text('Текущий результат — измерения CUDA-пилотов. '
                               'Показатели качества после пяти эпох, сравнения Test и примеры обученных моделей отсутствуют.')))
    else:
        paired_validation = []
        for width in WIDTHS:
            for fold in FOLDS:
                for seed in SEEDS:
                    a = data['fits'].get(fit_key(fold,width,'all',seed))
                    b = data['fits'].get(fit_key(fold,width,'deep',seed))
                    if a and b:
                        rates = [fit['result']['history'][fit['result']['chosen_epoch']-1]['metrics']['score']
                                 for fit in (a,b)]
                        paired_validation.append(dict(width=width,fold=fold,seed=seed,delta=rates[0]-rates[1]))
        data['partial_validation'] = paired_validation
        pages.append(page('results','Частичные результаты Validation',
                          text(f'Завершённых пар «все уровни − глубокий» на Validation {len(paired_validation)}. '
                               'Полные истории и разницы по seed сохранены в JSON. Для итоговой сводки Test '
                               'требуются все 60 обучений и оценок.')))
    for width in WIDTHS:
        chart = curves(data, width, output/f'curves_{width}.png')
        if chart is not None:
            pages.append(page('results',f'Кривые обучения · ширина {width}',
                              figure(chart,'Линия показывает среднее по завершённым запускам. '
                                    'Заливка показывает минимум и максимум.', 'История и training_loss.csv', 365)))
    if finished:
        for fold in FOLDS:
            chart, caption = examples(root, fold, 'polyphonic', output/f'clip_fold{fold:02d}.png')
            pages.append(page('results',f'Полифонический пример · fold {fold:02d}',
                              figure(chart,caption,'Зарегистрированные предсказания Test, seed 42',378)))
        folder = root/'evaluation'/fit_key(1,128,'all',42)
        example = read(folder/'examples.json')['polyphonic']
        with np.load(folder/example['file']) as bundle:
            maps = [bundle[f'encoder_{i}'] for i in range(3)]
        fig, axes = plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
        for i, (ax, values) in enumerate(zip(axes,maps),1):
            ax.imshow(values.T, aspect='auto', origin='lower', cmap='magma')
            ax.set(title=f'Encoder {i}',xlabel='Кадр окна',ylabel='Частотная позиция')
        graphic = save_plot(fig,output/'encoder_maps.png')
        pages.append(page('results','Признаки трёх уровней',
                         figure(graphic, f'Fold 01, {example["item"]}. Каждая карта усреднена по каналам.'
                                ' Показано первое 33-кадровое окно фрагмента.',
                                'Encoder hooks, Test fold 01, 128 все, seed 42', 285)))
    for size in dict.fromkeys(p['request']['batch_size'] for p in data['pilots']):
        rows = [['Вариант','Параметры','Train p75, мс','Val, мс','VRAM, ГиБ','RAM, ГиБ','Точное resume']]
        for pilot in data['pilots']:
            q, r = pilot['request'], pilot['result']
            if q['batch_size'] != size:
                continue
            rows.append([SHORT[q['width'],q['scale']], r.get('parameters','н/д'),
                dec(r['training_step_p75']*1000,1) if r['available'] else 'н/д',
                dec(r['validation_batch_seconds']*1000,1) if r['available'] else 'н/д',
                dec(r['peak_vram_bytes']/GIB,2), dec(r['peak_ram_bytes']/GIB,2),
                'да' if r.get('exact_cuda_resume') else 'нехватка VRAM'])
        blocks = [table(rows,'Пилоты Train/Validation fold 01'),
                  text('VRAM — максимальный резерв аллокатора PyTorch. Накладное время на проверку данных '
                       'и checkpoint учтено отдельно от измеренного времени батча.')]
        forecast = gate.get('forecast_total_seconds')
        if forecast is not None and gate.get('batch_size') == size:
            blocks.append(text(f'Первый прогноз {dec(forecast/3600,2)} GPU-ч с запасом 30%. Порог допуска {threshold} GPU-ч.'))
        if wide and gate.get('batch_size') == size:
            blocks.append(text(f'После компактной серии пересчёт дал {dec(wide["forecast_total_seconds"]/3600,2)} GPU-ч.'))
        pages.append(page('cost',f'Пилоты · батч {size}', *blocks))
    if not data['pilots']:
        pages.append(page('cost','Вычислительный расход',
                          text(f'Учтено {dec(used,3)} GPU-ч. Завершённых пилотов нет.')))
    if data['fits']:
        rows = [['Вариант','Обучений','Fit, мин','Оценка, мин','VRAM, ГиБ','RAM, ГиБ']]
        for variant in VARIANTS:
            fits = [f['result'] for f in data['fits'].values() if (f['width'],f['scale']) == variant]
            evaluation = [e['elapsed_seconds']/60 for key,e in data['evaluations'].items()
                          if (data['fits'][key]['width'],data['fits'][key]['scale']) == variant]
            if fits:
                rows.append([SHORT[variant],len(fits),dec(statistics.mean(f['elapsed_seconds']/60 for f in fits),1),
                             dec(stats(evaluation)['mean'],1),dec(max(f['peak_vram_bytes'] for f in fits)/GIB,2),
                             dec(max(f['peak_ram_bytes'] for f in fits)/GIB,2)])
        pages.append(page('cost','Стоимость завершённых запусков',
                          table(rows,'Среднее время, пиковые ресурсы в каждом варианте.')))
    pages += [
        page('limitations','Как читать сравнение',
             *interpretation,
             text('Пара внутри ширины меняет вход Mamba, оставляя головам полный вектор. Сравнение 128 и 1792 '
                  'включает эффект проекций. Историческая широкая модель из опыта 29 ноября использовала выход '
                  'Mamba без полного остаточного пути.'),
             text('Фолды GuitarSet уже использовались. Test-гитарист отделён от Train внутри каждого фолда, '
                  '30 композиций повторяются. Разброс по seed описывает чувствительность к инициализации. '
                  'Среднее по пяти фолдам относится к пяти протестированным гитаристам.'),
             text('Следующий самостоятельный вопрос — подтверждаются ли различия на новых записях и при другой '
                  'длине окна. Для него потребуются отдельная регистрация и фиксированный контроль.')),
        page('sources','Проверки и источники',
             text('Код модели, режимы запуска, манифесты и доступные артефакты перечислены с SHA-256 в results.json.'),
             text('Регистрация SHA-256 ' + data['registration_sha256'] + '.'),
             text('Формирование блоков, маски, критерий Validation и метрики используют существующий код GuitarSet. '
                  'CPU-тесты проверяют остаточный путь, временной порядок, выбор уровней и обратное распространение. '
                  'Пилоты проверяют обновление параметров и точность возобновления с AdamW и RNG.')),
    ]
    source_index = [dict(path=p,sha256=h) for p,h in sorted(data['sources'].items())]
    render(dict(schema_version=1, kind='research', title='GuitarSet · Mamba 128 и 1792',
                subtitle='Отчёт для Вали. Ширина и доступ к уровням Encoder.', pages=pages, sources=source_index), output)
    (output/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    build(args.root, args.output)


if __name__ == '__main__':
    main()
