"""Render registered GOAT results through the common project report generator."""
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from goat_stage.common import CONFIG, digest, read
from reporting.common import render
from .e2e_model import NAMES, SEEDS, counts

DISPLAY = dict(zip(NAMES, ('TabCNN', 'U-Net', 'Truncated U-Net')))
METRICS = ('tab_f1', 'pitch_f1', 'tdr', 'exact_match')
SOURCE = 'https://archives.ismir.net/ismir2019/paper/000033.pdf'
PALETTE = {'pointwise': '#176b82', 'mamba': '#ab522d'}


def text(value):
    return dict(type='text', text=value)


def table(rows, source):
    return dict(type='table', rows=rows, source=str(source))


def figure(path, caption, source, height=305):
    return dict(type='figure', path=str(path), caption=caption, source=str(source), height=height)


def page(section, title, *blocks):
    return dict(section=section, title=title, blocks=blocks)


def fmt(value):
    return 'н/д' if value is None else f'{value:.4f}'


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def architecture(path):
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.axis('off')
    xs = [.07, .28, .50, .71, .92]
    for row, (name, middle, after) in enumerate((
        ('TabCNN', '128 × 128', 'Flatten'),
        ('U-Net', '128 × 32', 'Decoder + skips'),
        ('Truncated U-Net', '128 × 64', 'Pooling всех skips'),
    )):
        y = .86 - row * .25
        labels = ('Log-Mel\n33 × 256', name + '\nEncoder',
                  'Точка вставки\n' + middle, after, '17 × 6 × 26\nлогитов')
        for x, label in zip(xs, labels):
            ax.text(x, y, label, ha='center', va='center', fontsize=11, transform=ax.transAxes,
                    bbox=dict(boxstyle='round,pad=.38', facecolor='#ffe9dd' if x == .50 else '#eaf3f6',
                              edgecolor='#b0603f' if x == .50 else '#4a7d89'))
        for left, right in zip(xs, xs[1:]):
            ax.annotate('', xy=(right - .08, y), xytext=(left + .08, y), xycoords=ax.transAxes,
                        arrowprops=dict(arrowstyle='->', color='#51727a', lw=1.4))
    ax.text(.5, .045, 'Контроль: Identity  |  Mamba: Linear → LN → 2 слоя в каждом направлении → Concat → Linear + вход',
            ha='center', va='center', fontsize=11, transform=ax.transAxes)
    return save(fig, path)


def curves(root, name, fits, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.8), layout='constrained')
    for kind, color in PALETTE.items():
        for seed in SEEDS:
            key = f'{name}_{kind}_{seed}'
            report = read(fits[key]['report'])
            history = report['history']
            epochs = [r['epoch'] for r in history]
            label = ('Mamba' if kind == 'mamba' else 'Покадровая') + f', {seed}'
            for ax, values in zip(axes.flat, (None, [r['metrics']['loss'] for r in history],
                      [r['metrics']['macro']['tab_f1'] for r in history], [r['metrics']['macro']['pitch_f1'] for r in history])):
                if values is None:
                    trace = np.loadtxt(root / 'fits' / key / 'training_loss.csv', delimiter=',', ndmin=2)
                    # Resume can replay a recorded row. Use the last observation for each committed cursor.
                    observed = {(int(e), int(b)): loss for e, b, _, loss in trace}
                    values = [np.mean([loss for (e, _), loss in observed.items() if e == epoch]) for epoch in epochs]
                ax.plot(epochs, values, color=color, alpha=.45 + .25 * (seed - 42), marker='o', label=label)
    for ax, title in zip(axes.flat, ('Train loss', 'Validation loss', 'Validation Tab F1', 'Validation Pitch F1')):
        ax.set(title=title, xticks=range(1, 6), xlabel='Эпоха')
        ax.grid(alpha=.23)
    axes[0, 0].legend(fontsize=8, ncols=2)
    return save(fig, path)


def examples(root, name, path, example):
    folders = [root / 'evaluation' / f'{name}_{kind}_42' for kind in PALETTE]
    entries = [read(folder / 'examples.json').get(example) for folder in folders]
    if not all(entries):
        return None
    if entries[0]['item'] != entries[1]['item'] or entries[0]['start_frame'] != entries[1]['start_frame']:
        raise ValueError('Example identities differ within a pair')
    arrays = [np.load(folder / entry['file']) for folder, entry in zip(folders, entries)]
    try:
        ref = arrays[0]
        fig, axes = plt.subplots(4, 1, figsize=(11.5, 5.6), sharex=True, layout='constrained',
                                gridspec_kw=dict(height_ratios=[1.4, 1, 1, 1]))
        length = len(ref['mel'])
        seconds = np.arange(length) * .016
        axes[0].imshow(ref['mel'].T, aspect='auto', origin='lower', extent=(0, length * .016, 0, 256), cmap='magma')
        axes[0].set_ylabel('Mel')
        for ax, label, data in zip(axes[1:], ('Эталон', 'Покадровая', 'Mamba'),
                                  (ref['labels'], ref['prediction'], arrays[1]['prediction'])):
            labels, mask = ref['labels'], ref['mask']
            for string in range(6):
                missing = ~mask[:, string]
                ax.scatter(seconds[missing], np.full(missing.sum(), string + 1), marker='s', s=11, c='#dadada')
                sounding = mask[:, string] & (data[:, string] < 25)
                errors = (data[:, string] != labels[:, string]) & mask[:, string]
                ax.scatter(seconds[errors], np.full(errors.sum(), string + 1), marker='x', s=22, c='#b73e2e')
                for frame in np.flatnonzero(sounding):
                    ax.text(seconds[frame], string + 1, str(int(data[frame, string])), ha='center', va='center',
                            fontsize=7, color='#111111')
            ax.set(ylabel=label, yticks=[1, 3, 6], ylim=(6.6, .4))
        axes[-1].set_xlabel('Секунды от начала фрагмента')
        errors = []
        for array in arrays:
            y, pred, mask = (array[key] for key in ('labels', 'prediction', 'mask'))
            same = mask & (y == pred)
            missed = mask & (y < 25) & (pred == 25)
            false = mask & (y == 25) & (pred < 25)
            wrong_fret = mask & (y < 25) & (pred < 25) & ~same
            match = counts(pred, y, mask, np.ones(len(y), dtype=bool))
            transitions = np.zeros_like(mask)
            transitions[1:] = mask[1:] & mask[:-1] & (y[1:] != y[:-1])
            errors.append(dict(missed=int(missed.sum()), false=int(false.sum()), wrong_fret=int(wrong_fret.sum()),
                               pitch_without_exact_position=int(match[3]-match[0]),
                               transition_errors=int((transitions & ~same).sum())))
        return save(fig, path), entries[0], errors
    finally:
        for array in arrays:
            array.close()


def activations(root, name, path):
    folder = root / 'evaluation' / f'{name}_mamba_42'
    entries = read(folder / 'examples.json')
    if not entries:
        return None
    entry = entries.get('simple', next(iter(entries.values())))
    with np.load(folder / entry['file']) as data:
        names = list(entry['shapes'])
        fig, axes = plt.subplots(2, (len(names) + 1) // 2, figsize=(11, 5), squeeze=False, layout='constrained')
        for ax, key in zip(axes.flat, names):
            value = data[key]
            ax.imshow(value.T, origin='lower', aspect='auto', cmap='coolwarm')
            ax.set(title=f'{key}  {entry["shapes"][key]}', xlabel='Кадр контекста')
        for ax in list(axes.flat)[len(names):]:
            ax.axis('off')
    return save(fig, path), entry


def assemble(root, output):
    admission_path = root / 'admission.json'
    admission = read(admission_path)
    registration = read(root / 'registration.json')
    old = root.parent / 'goat_mamba_20261021'
    historical_pairs = old / 'final_report_v1/primary_pairs.json'
    reference = [old / 'data_admission_masked_v5.json', old / 'mel_cache_v1/registration.json',
                 historical_pairs, old / 'final_report_v1/report_complete.json']
    reference += sorted(root.glob('resume_*.json'))
    sources = {str(path): digest(path) for path in (admission_path, root / 'registration.json', *reference)}
    for row in admission['pilots']:
        path = Path(row['path'])
        if digest(path) != row['sha256']:
            raise ValueError('Pilot receipt changed')
        sources[str(path)] = row['sha256']
    complete_path = root / 'compute_complete.json'
    complete = complete_path.exists()
    if not complete and admission['admitted']:
        raise ValueError('The admitted experiment is still running')
    output.mkdir(parents=True, exist_ok=False)
    title = 'GOAT · Mamba со сквозным обучением'
    status = 'Завершено 18 обучений' if complete else 'Выполнены пилоты. Основная серия не допущена.'
    diagram = architecture(output / 'architecture.png')
    forecast = admission['forecast_seconds']
    forecast_note = f'Прогноз с запасом 30% — {forecast / 3600:.2f} ч.' if forecast is not None else 'Общий батч не прошёл проверку памяти.'
    pages = [
        page('summary', '1–2. Эксперимент и гипотеза',
             text(f'{root.name} · {datetime.now().astimezone():%Y-%m-%d %H:%M %z}. {status}'),
             text('Проверяем, повышает ли двунаправленная Mamba качество определения струны и лада, когда свёрточные веса обучаются вместе с ней. Для каждой архитектуры есть покадровый контроль с теми же начальными весами общих слоёв.'),
             text('Словарь. Bottleneck — представление между encoder и decoder. Skip connection передаёт признаки напрямую. Tab F1 оценивает струну и лад, Pitch F1 — высоту. TDR измеряет долю правильных позиций среди совпавших высот.')),
        page('protocol', '3 и 6. Условия обучения',
             text('FP32, AdamW, LR 0,0003, WD 0, пять полных эпох. Seed 42, 43 и 44. Общие условия внутри каждой пары. Все участвующие параметры обучаемые. Без LoRA. Лучшая эпоха определяется по Validation Tab F1 с выбором ранней при равенстве.'),
             text(f'Общий батч окон — {admission["batch_size"]}. Маскированная кросс-энтропия с весом тишины 0,1. Входы окна не пересекают границы записи. Края дополняются ближайшим кадром, а дополненные цели исключаются.')),
        page('architecture', '5. Архитектуры и формы тензоров',
             figure(diagram, 'Формы в точке вставки указаны на кадр как каналы × частотные позиции.', 'goat_stage/training/e2e_model.py'),
             text('В каждом направлении два остаточных слоя Mamba-1. Размер 128, d_state 16, d_conv 4, expand 2, dropout 0,1. На выходе Mamba сохраняет входную форму.')),
        page('data', '4. Данные и маски',
             text('GOAT masked_v5. Train/Validation/Test — 36/9/3 исполнения, 288 версий DI и усилителей. Log-Mel с частотой 16 кГц, STFT 2048, шагом 256 и 256 Mel-полосами. Контекст 33 кадра, центральные 17 целей, шаг 17.'),
             text('Цели — 6 струн × 26 классов. Лады 0–24, тишина 25, неизвестная метка 255. Струны с неизвестными метками исключены из Tab и Pitch. Exact Match применяется только к полностью известным кадрам. Test использован ранее, подтверждено 30,121% меток «струна × кадр».')),
    ]
    if not complete:
        pilot_rows = [['Модель', 'Статус', 'Train, с/батч', 'Val, с/батч', 'VRAM, ГиБ']]
        for row in admission['pilots']:
            path = Path(row['path'])
            result = read(path)
            pilot_rows.append([path.parent.name.replace('Frequency', ''), 'OOM' if result.get('oom') else 'Пройден',
                               fmt(result.get('training_step_p75')), fmt(result.get('validation_batch_seconds')),
                               f'{result["peak_vram_bytes"] / 2**30:.2f}'])
        for offset in range(1, len(pilot_rows), 6):
            pages.append(page('results', '7–10. Результаты ресурсных пилотов',
                              table([pilot_rows[0], *pilot_rows[offset:offset + 6]], admission_path),
                              text('Пилоты проверяют градиенты, возобновление и ресурсы. Метрики полноценного обучения и Test отсутствуют.')))
    else:
        registry_path = root / 'final_registry.json'
        registry = read(registry_path)
        receipt = read(complete_path)
        if digest(registry_path) != receipt['registry_sha256']:
            raise ValueError('Final registry changed')
        sources.update({str(path): digest(path) for path in (registry_path, complete_path)})
        fits = registry['fits']
        evaluated = {}
        for key, row in receipt['evaluations'].items():
            path = Path(row['path'])
            if digest(path) != row['sha256'] or digest(fits[key]['report']) != fits[key]['report_sha256']:
                raise ValueError('Fit or evaluation receipt changed')
            evaluated[key] = read(path)['metrics']
            sources[str(path)] = row['sha256']
            sources[fits[key]['report']] = fits[key]['report_sha256']
        for fit in fits.values():
            fit_report = read(fit['report'])
            if len(fit_report['history']) != 5 or fit_report['trainable'] != fit_report['parameters']:
                raise ValueError('Unexpected epoch count or frozen parameters')
            for stem, checkpoint in fit_report['checkpoints'].items():
                path = Path(fit['best_path']).with_name(stem + '.pt')
                if digest(path) != checkpoint['sha256']:
                    raise ValueError('Checkpoint differs from fit receipt')
                sources[str(path)] = checkpoint['sha256']
        for path in (root / 'evaluation').rglob('examples.json'):
            sources[str(path)] = digest(path)
            for entry in read(path).values():
                array_path = path.with_name(entry['file'])
                sources[str(array_path)] = digest(array_path)
        for path in (root / 'fits').rglob('training_loss.csv'):
            sources[str(path)] = digest(path)
        if len(evaluated) != 18:
            raise ValueError('Expected 18 evaluation receipts')
        conclusions = []
        examples_data = {}
        for name in NAMES:
            rows = [['Вариант', 'Seed', 'Эпоха', 'Train Tab F1', 'Val Tab F1', 'Test Tab F1']]
            differences = []
            deltas = []
            val_deltas = []
            for seed in SEEDS:
                for kind in PALETTE:
                    key = f'{name}_{kind}_{seed}'
                    values = [fmt(evaluated[key][s]['macro']['tab_f1']) for s in ('train', 'val', 'test')]
                    rows.append([kind, seed, read(fits[key]['report'])['chosen_epoch'], *values])
                m, p = (evaluated[f'{name}_{k}_{seed}']['test'] for k in ('mamba', 'pointwise'))
                delta = m['macro']['tab_f1'] - p['macro']['tab_f1']
                deltas.append(delta)
                val_deltas.append(evaluated[f'{name}_mamba_{seed}']['val']['macro']['tab_f1'] -
                                  evaluated[f'{name}_pointwise_{seed}']['val']['macro']['tab_f1'])
                differences.append([seed, fmt(delta),
                                    *[fmt(m['items'][item]['tab_f1'] - p['items'][item]['tab_f1']) for item in m['items']]])
            favorable = sum(delta > 0 for delta in deltas)
            unfavorable = sum(delta < 0 for delta in deltas)
            conclusions.append(f'{DISPLAY[name]}. Средняя разница Tab F1 {np.mean(val_deltas):+.4f} на Validation '
                               f'и {np.mean(deltas):+.4f} на Test. '
                               f'На Test улучшение у {favorable} из 3 seed, ухудшение у {unfavorable} из 3.')
            pages.append(page('results', f'7–8. {DISPLAY[name]} · качество по seed',
                              table(rows, registry_path),
                              table([['Seed', 'Δ Test Tab F1', *m['items']], *differences], complete_path)))
            summary = [['Split', 'Вариант', 'Tab F1', 'Pitch F1', 'TDR', 'Exact Match']]
            for split in ('train', 'val', 'test'):
                for kind in PALETTE:
                    vals = []
                    for key in METRICS:
                        x = [evaluated[f'{name}_{kind}_{seed}'][split]['macro'][key] for seed in SEEDS]
                        x = [v for v in x if v is not None]
                        vals.append(f'{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}' if len(x) > 1 else fmt(x[0] if x else None))
                    summary.append([split, kind, *vals])
            pages.append(page('results', f'8 и 11. {DISPLAY[name]} · сводка метрик',
                              table(summary, complete_path),
                              text('В таблице среднее и выборочное стандартное отклонение по seed. Числители, знаменатели, минимум и максимум доступны в results.json и связанных квитанциях.')))
            trace = curves(root, name, fits, output / f'{name}_curves.png')
            pages.append(page('results', f'7. {DISPLAY[name]} · кривые обучения',
                              figure(trace, 'Обучающие потери усреднены по батчам эпохи. Цвет обозначает вариант.', registry_path)))
            features = activations(root, name, output / f'{name}_activations.png')
            if features:
                path, entry = features
                pages.append(page('results', f'9. {DISPLAY[name]} · внутренние признаки',
                                  figure(path, f'{entry["item"]}, DI, кадр {entry["start_frame"]}. Свёрточные карты усреднены по каналам.', root / 'evaluation' / f'{name}_mamba_42/examples.json')))
            for example in ('simple', 'polyphonic', 'ambiguous', 'transitions'):
                clip = examples(root, name, output / f'{name}_{example}.png', example)
                if clip:
                    path, entry, errors = clip
                    examples_data[f'{name}_{example}'] = dict(clip=entry, pointwise=errors[0], mamba=errors[1])
                    error_summary = []
                    for label, error in zip(('Покадровая', 'Mamba'), errors):
                        error_summary.append(
                            f'{label}. Пропуски {error["missed"]}, ложные ноты {error["false"]}, '
                            f'ошибки лада на звучащей струне {error["wrong_fret"]}, '
                            f'совпадения высоты без точной позиции {error["pitch_without_exact_position"]}, '
                            f'ошибки на переходах {error["transition_errors"]}.')
                    pages.append(page('results', f'10. {DISPLAY[name]} · {example}',
                                      figure(path, f'{entry["item"]}, DI, кадр {entry["start_frame"]}, {entry["frames"] * .016:.3f} с. Серый — маска, красный × — ошибка.', root / 'evaluation' / f'{name}_mamba_42/examples.json', height=280),
                                      *[text(line) for line in error_summary]))
        pages.append(page('results', '12–13. Устойчивость наблюдаемого эффекта',
                          *[text(line) for line in conclusions],
                          text('Три seed отражают вариативность оптимизации на одном и том же наборе данных. Три тестовых исполнения ограничивают вывод о переносимости.')))
        rows = [['Модель', 'Вариант', 'Параметры', 'Среднее, ч', 'Пик VRAM, ГиБ']]
        for name in NAMES:
            for kind in PALETTE:
                reports = [read(fits[f'{name}_{kind}_{seed}']['report']) for seed in SEEDS]
                rows.append([DISPLAY[name], kind, reports[0]['parameters'],
                             f'{np.mean([r["elapsed_seconds"] for r in reports]) / 3600:.2f}',
                             f'{max(r["peak_vram_bytes"] for r in reports) / 2**30:.2f}'])
        pages.append(page('cost', '11. Стоимость и размер моделей', table(rows, registry_path),
                          text('Число замороженных параметров — 0. Время включает валидацию и запись checkpoint.')))
        pages.append(page('cost', '15. Ресурсный итог эксперимента',
                          text(f'Пилоты, обучение и оценка заняли {receipt["used_seconds"] / 3600:.2f} из 72 активных GPU-часов. {forecast_note}'),
                          text('Учёт исключает время отключения ПК. После восстановления продолжен тот же checkpoint и использованы семь готовых прогонов.')))
    if not complete:
        pages.append(page('cost', '11. GPU-бюджет и решение о допуске',
                          text(f'Израсходовано на пилоты {admission["pilot_seconds"] / 3600:.3f} GPU-ч. {forecast_note}'),
                          text('Порог допуска 66 часов. Общий лимит 72 часа, включая резерв.')))
    old_rows = read(historical_pairs)
    historic = (
        f'Октябрьский этап с замороженными признаками. Test Tab F1 в среднем '
        f'{np.mean([r["mamba"] for r in old_rows]):.4f} у Mamba и '
        f'{np.mean([r["control"] for r in old_rows]):.4f} у контроля. '
        'Условия и расположение Mamba отличались. Для оценки вклада заморозки нужен парный эксперимент '
        'при одинаковой архитектуре, данных и инициализации.'
    )
    pages.extend([
        page('limitations', '12–15. Интерпретация, ограничения и следующий шаг',
             text('GOAT Test содержит только три исполнения одного гитариста. Отсутствие полной разметки ограничивает обобщение и наблюдаемые ошибки. Покадровый TDR использует совпадения высот с учётом кратности унисонов. При нулевом знаменателе оценка отсутствует.'),
             text(historic if complete else
                  'Пилоты не проверяют гипотезу о качестве. Прежде чем запускать основную серию, нужно согласовать вычислительный объём и повторно проверить прогноз на всех сравниваемых вариантах.')),
        page('sources', '16. Источники и воспроизводимость',
             text('Wiggins & Kim. Guitar Tablature Estimation with a Convolutional Neural Network. ISMIR 2019, §4.1 и §4.3.'),
             text(SOURCE), text('Данные и настройки — исходная регистрация GOAT, registration.json и admission.json. Индекс с SHA-256 находится в results.json.')),
    ])
    payload = dict(status=status, sources=sources, protocol=registration, admission=admission)
    if complete:
        payload['evaluations'] = evaluated
        payload['example_errors'] = examples_data
        payload['historical_pairs'] = old_rows
        payload['statistics'] = {}
        for name in NAMES:
            for kind in PALETTE:
                key = f'{name}_{kind}'
                payload['statistics'][key] = {}
                for role in ('train', 'val', 'test'):
                    stats = {}
                    for metric in METRICS:
                        values = [evaluated[f'{key}_{seed}'][role]['macro'][metric] for seed in SEEDS]
                        values = [x for x in values if x is not None]
                        stats[metric] = (dict(n=len(values), mean=float(np.mean(values)), min=min(values), max=max(values),
                                              sd=float(np.std(values, ddof=1)) if len(values) > 1 else None) if values else None)
                    payload['statistics'][key][role] = stats
    import json
    (output / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    render(dict(schema_version=1, kind='research', title=title, subtitle=status, pages=pages,
                sources=list(sources), footer=root.name), output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_id')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assemble(Path(read(CONFIG)['data_root']) / 'goat' / args.experiment_id, args.output)


if __name__ == '__main__':
    main()



