"""GuitarSet report from audited receipts, with paired GOAT comparisons."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from goat_stage.common import CONFIG, digest, read
from reporting.common import render
from .e2e_model import NAMES, SEEDS
from .e2e_report import DISPLAY, METRICS, architecture, curves, examples, activations, figure, fmt, page, table, text

ROLES = ('train', 'val', 'test')
KINDS = ('pointwise', 'mamba')


def aggregate(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return dict(n=len(valid), mean=float(np.mean(valid)), sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                min=min(valid), max=max(valid))


def summarize(evaluations):
    return {f'{name}_{kind}': {
        role: {metric: aggregate([evaluations[f'{name}_{kind}_{seed}'][role]['macro'][metric] for seed in SEEDS])
               for metric in METRICS} for role in ROLES}
        for name in NAMES for kind in KINDS}


def verify(root):
    registry_path = root / 'final_registry.json'
    complete_path = root / 'compute_complete.json'
    complete, registry = read(complete_path), read(registry_path)
    if digest(registry_path) != complete['registry_sha256'] or len(registry['fits']) != 18:
        raise ValueError('Invalid final GuitarSet registry')
    evaluations = {}
    sources = {}
    for key, fit in registry['fits'].items():
        report_path = Path(fit['report'])
        report = read(report_path)
        if (digest(report_path) != fit['report_sha256'] or len(report['history']) != 5 or
                report['parameters'] != report['trainable'] or
                max(report['history'], key=lambda r: r['metrics']['score'])['epoch'] != report['chosen_epoch']):
            raise ValueError('Invalid training receipt or checkpoint selection: ' + key)
        sources[str(report_path)] = fit['report_sha256']
        for kind, receipt in report['checkpoints'].items():
            checkpoint = report_path.with_name(kind + '.pt')
            if digest(checkpoint) != receipt['sha256']:
                raise ValueError('Checkpoint changed: ' + str(checkpoint))
            sources[str(checkpoint)] = receipt['sha256']
        row = complete['evaluations'][key]
        eval_path = Path(row['path'])
        data = read(eval_path)
        if (digest(eval_path) != row['sha256'] or data['registry_sha256'] != complete['registry_sha256'] or
                eval_path.with_name('request.json').stat().st_mtime_ns < registry_path.stat().st_mtime_ns or
                len(data['metrics']['test']['items']) != 59 or data['metrics']['test']['pooled']['coverage'] != 1):
            raise ValueError('Invalid GuitarSet Test receipt: ' + key)
        evaluations[key] = data['metrics']
        sources[str(eval_path)] = row['sha256']
    for pattern in ('fits/*/training_loss.csv', 'evaluation/*/examples.json', 'evaluation/*/*.npz'):
        for path in root.glob(pattern):
            sources[str(path)] = digest(path)
    return registry['fits'], evaluations, sources


def score(stats, name, kind, role, key):
    value = stats[f'{name}_{kind}'][role][key]
    return None if value is None else value['mean']


def pair_rows(evaluations, name):
    rows = []
    for seed in SEEDS:
        roles = {}
        for role in ROLES:
            p = evaluations[f'{name}_pointwise_{seed}'][role]
            m = evaluations[f'{name}_mamba_{seed}'][role]
            differences = {}
            for metric in METRICS:
                a, b = m['macro'][metric], p['macro'][metric]
                differences[metric] = a - b if a is not None and b is not None else None
            roles[role] = differences
            if role == 'test':
                roles['test_recording_delta'] = {
                    key: m['items'][key]['tab_f1'] - p['items'][key]['tab_f1']
                    if m['items'][key]['tab_f1'] is not None and p['items'][key]['tab_f1'] is not None else None
                    for key in p['items']}
        rows.append(dict(seed=seed, **roles))
    return rows


def assemble(root, output, goat_results):
    admission_path = root / 'admission.json'
    registry_path = root / 'final_registry.json'
    manifest_path = root / 'sequence_cache/manifest.json'
    admission, manifest = read(admission_path), read(manifest_path)
    forecast = admission['forecast_seconds']
    if not admission['admitted']:
        raise ValueError('Production not admitted; use resource receipts')
    fits, evaluations, sources = verify(root)
    stats = summarize(evaluations)
    goat = summarize(read(goat_results)['evaluations'])
    paired = {name: pair_rows(evaluations, name) for name in NAMES}
    output.mkdir(parents=True, exist_ok=False)
    diagram = architecture(output / 'architecture.png')
    receipt = read(root / 'compute_complete.json')
    for path in (admission_path, manifest_path, registry_path, goat_results, root/'GOAT_FINDINGS.md',
                 root/'registration.json', root/'compute_complete.json', root/'gpu_budget_72h.json'):
        sources[str(path)] = digest(path)
    for pilot in admission['pilots']:
        p = Path(pilot['path'])
        if digest(p) != pilot['sha256']:
            raise ValueError('Pilot receipt changed')
        sources[str(p)] = pilot['sha256']
    title = 'GuitarSet · Mamba со сквозным обучением'
    overview = [['Архитектура', 'Покадровая', 'Mamba', 'Δ Tab F1', 'Пар с приростом']]
    comparisons = [['Архитектура', 'GOAT Validation', 'GuitarSet Validation', 'GOAT Test', 'GuitarSet Test']]
    for name in NAMES:
        p, m = (score(stats, name, kind, 'test', 'tab_f1') for kind in KINDS)
        won = sum(row['test']['tab_f1'] > 0 for row in paired[name])
        overview.append([DISPLAY[name], fmt(p), fmt(m), f'{m-p:+.4f}', f'{won}/3'])
        comparisons.append([DISPLAY[name], *[
            f'{score(dataset, name, "mamba", split, "tab_f1")-score(dataset, name, "pointwise", split, "tab_f1"):+.4f}'
            for split in ('val', 'test') for dataset in (goat, stats)]])
    pages = [
        page('summary', title,
             text(f'{root.name} · {datetime.now().astimezone():%Y-%m-%d %H:%M %z}. 18 обучений, пять эпох каждое.'),
             text('Гипотеза. Временной контекст помогает определять струну и лад на записи другого гитариста. В каждой паре сравниваем модели с одинаковыми начальными весами общих слоёв.'),
             table(overview, registry_path),
             text('Test Tab F1 усреднён по 59 записям, затем по трём seed. Tab F1 — качество определения позиции, Pitch F1 — высоты, TDR — доля совпавших позиций среди совпавших высот. Exact Match — полное совпадение кадра.')),
        page('protocol', 'Протокол обучения и оценка',
             text(f'Полностью обучаемые веса, AdamW, LR 0,0003, WD 0, FP32, seed 42/43/44. Батч {admission["batch_size"]} окон. Кросс-энтропия с весом тишины 0,1. Эпоха выбрана по Validation Tab F1, при равенстве взята ранняя.'),
             text('Реестр всех 18 checkpoint закреплён до Test. Для позиции требуется точное совпадение струны, лада и кадра. Pitch сопоставляет высоты в кадре с учётом повторов одной высоты. TDR использует число совпавших высот в знаменателе. Без совпавших высот TDR отсутствует.')),
        page('architecture', 'Три пары архитектур',
             figure(diagram, 'Точка вставки Mamba и форма тензора на кадр. Покадровая модель использует Identity.', 'goat_stage/training/e2e_model.py'),
             text('Два остаточных слоя Mamba в каждом направлении. d_model=128, d_state=16, d_conv=4, expand=2, dropout=0,1.')),
        page('data', 'GuitarSet · аудио и разделение по исполнителям',
             table([['Split', 'Исполнители', 'Записей', 'Кадров'], *[
                 [role, performers, sum(r['split'] == role for r in manifest['records']),
                  sum(r['frames'] for r in manifest['records'] if r['split'] == role)]
                 for role, performers in zip(ROLES, ('02–05', '01', '00'))]], manifest_path),
             text('Mono mic, 16 кГц, STFT 2048, шаг 256, 256 Log-Mel полос. Окно 33 кадра, 17 центральных целей, шаг 17. На границе используется ближайший кадр, дополненные цели исключены. Классы 0–24 — лады, 25 — тишина.'),
             text(f'Fold 00 из ранее зафиксированного протокола. Карантин: {len(manifest["quarantined"])} записей. Точные дубликаты между частями отсутствуют. Общих композиций между Train и Test: {len(manifest["composition_overlap"])}. Покрытие разметки Test — 100%.')),
        page('results', 'Сравнение с GOAT',
             table(comparisons, goat_results),
             text('В таблице разница Mamba минус покадровый контроль. GOAT и GuitarSet различаются гитаристами, акустикой, разметкой и протоколом разделения. Сопоставим знак и величину эффекта внутри набора, абсолютные значения зависят от набора.')),
    ]
    example_errors = {}
    for name in NAMES:
        rows = [['Вариант', 'Seed', 'Эпоха', 'Train Tab F1', 'Val Tab F1', 'Test Tab F1']]
        for seed in SEEDS:
            for kind in KINDS:
                key = f'{name}_{kind}_{seed}'
                rows.append([kind, seed, read(fits[key]['report'])['chosen_epoch'],
                             *[fmt(evaluations[key][role]['macro']['tab_f1']) for role in ROLES]])
        delta = [['Seed', 'Δ Val Tab F1', 'Δ Test Tab F1', 'Δ Test Pitch F1', 'Δ Test TDR']]
        delta += [[row['seed'], fmt(row['val']['tab_f1']),
                   *[fmt(row['test'][key]) for key in METRICS[:3]]] for row in paired[name]]
        pages.append(page('results', f'{DISPLAY[name]} · результаты и парные разницы', table(rows, registry_path), table(delta, registry_path)))
        summary = [['Split', 'Вариант', 'Tab F1', 'Pitch F1', 'TDR', 'Exact Match']]
        for role in ROLES:
            for kind in KINDS:
                values = [stats[f'{name}_{kind}'][role][key] for key in METRICS]
                summary.append([role, kind, *[f'{v["mean"]:.3f} ± {v["sd"]:.3f}' if v and v['sd'] is not None
                                             else fmt(v['mean'] if v else None) for v in values]])
        pages.append(page('results', f'{DISPLAY[name]} · метрики и разброс',
                          table(summary, registry_path),
                          text('Среднее и выборочное стандартное отклонение по seed. Диапазоны и знаменатели сохранены в JSON.')))
        chart = curves(root, name, fits, output / f'{name}_curves.png')
        pages.append(page('results', f'{DISPLAY[name]} · кривые обучения',
                          figure(chart, 'Слева сверху — средняя потеря по обучающим батчам эпохи.', registry_path)))
        features = activations(root, name, output / f'{name}_activations.png')
        if features:
            path, entry = features
            pages.append(page('results', f'{DISPLAY[name]} · активации',
                              figure(path, f'Фрагмент {entry["item"]}. Свёрточные карты усреднены по каналам.',
                                     root / 'evaluation' / f'{name}_mamba_42/examples.json')))
        for example, label in (('simple', 'Одна нота'), ('polyphonic', 'Полифония'),
                               ('ambiguous', 'Неоднозначная позиция'), ('transitions', 'Переходы')):
            artifact = examples(root, name, output / f'{name}_{example}.png', example)
            if artifact:
                path, entry, errors = artifact
                example_errors[f'{name}_{example}'] = dict(clip=entry, pointwise=errors[0], mamba=errors[1])
                err = [['Вариант', 'Пропуски', 'Ложные ноты', 'Неверный лад', 'Pitch без позиции', 'Ошибки перехода']]
                err += [[kind, *row.values()] for kind, row in zip(KINDS, errors)]
                pages.append(page('results', f'{DISPLAY[name]} · {label}',
                                  figure(path, f'{entry["item"]} · кадр {entry["start_frame"]} · {entry["frames"]*.016:.3f} с. Красный × обозначает ошибку.',
                                         root / 'evaluation' / f'{name}_mamba_42/examples.json', height=265),
                                  table(err, registry_path)))
    cost = [['Архитектура', 'Вариант', 'Параметры', 'Среднее, ч', 'Пик VRAM, ГиБ']]
    for name in NAMES:
        for kind in KINDS:
            runs = [read(fits[f'{name}_{kind}_{s}']['report']) for s in SEEDS]
            cost.append([DISPLAY[name], kind, runs[0]['parameters'],
                         f'{np.mean([r["elapsed_seconds"] for r in runs])/3600:.2f}',
                         f'{max(r["peak_vram_bytes"] for r in runs)/2**30:.2f}'])
    pages.extend([
        page('cost', 'Параметры и вычислительная стоимость',
             table(cost, registry_path),
             text(f'Пилоты, обучение и оценка: {receipt["used_seconds"]/3600:.2f} GPU-ч. Прогноз с запасом: {forecast/3600:.2f} ч. Все параметры обучаемые.')),
        page('limitations', 'Интерпретация и следующий эксперимент',
             text('Проверен один отложенный гитарист. Три seed измеряют вариативность обучения, а не перенос на трёх разных людей. Повторяемые композиции также ограничивают вывод.'),
             text('Mamba добавляет параметры. Для изоляции эффекта времени нужен покадровый контроль сравнимой ёмкости. Для проверки переносимости нужен тот же протокол на остальных исполнителях. Сопоставлять парные результаты по гитаристам.'),
             text('Если разница Pitch F1 и Tab F1 сохраняется, отдельно проверить ошибку выбора позиции на неоднозначных высотах. Улучшение TDR следует проверять вместе с Tab F1 и Pitch F1.')),
        page('sources', 'Источники и воспроизводимость',
             text('GuitarSet prepared_precision_v2 и guitarset_performer_v1, fold 00. Индекс SHA-256, метрики, парные различия по записям и ошибки фрагментов включены в results.json.'),
             text('Wiggins & Kim, ISMIR 2019, §4.1 и §4.3. https://archives.ismir.net/ismir2019/paper/000033.pdf')),
    ])
    payload = dict(dataset='GuitarSet', fold=0, epochs=5, evaluations=evaluations, statistics=stats, paired=paired,
                   example_errors=example_errors, goat_comparison=comparisons, sources=sources)
    (output/'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    render(dict(schema_version=1, kind='research', title=title, pages=pages, sources=list(sources), footer=root.name), output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_id')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path(read(CONFIG)['data_root'])
    goat = root/'goat/goat_e2e_20261109/final_report_v1/results.json'
    assemble(root/'guitarset'/args.experiment_id, args.output, goat)


if __name__ == '__main__':
    main()
