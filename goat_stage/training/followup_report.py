"""Audit and render the GuitarSet/GOAT follow-up from sealed receipts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from goat_stage.common import CONFIG, digest, read
from reporting.common import render
from .e2e_model import SEEDS
from .e2e_report import DISPLAY, METRICS, architecture, activations, examples, figure, fmt, page, save, table, text
from .followup_model import NAMES, STRATA
from .followup_queue import ID, stamp

KEYS = (*METRICS, 'ambiguous_tdr')
LABELS = ('Tab F1', 'Pitch F1', 'TDR', 'Exact Match', 'TDR · несколько позиций')
PALETTE = dict(pointwise='#176b82', mamba='#ab522d', mlp='#675b98', conv='#337d58', position='#9a3f72')


def add_source(sources, path, expected=None):
    path = Path(path)
    sha = digest(path)
    if expected is not None and sha != expected:
        raise ValueError('Source receipt differs: '+str(path))
    sources[str(path)] = sha
    return read(path) if path.suffix == '.json' else None


def audit(root):
    sources = {}
    end = add_source(sources,root/'compute_complete.json')
    reg = add_source(sources,root/'registration.json',end['registration_sha256'])
    ledger = add_source(sources,root/'gpu_budget_24h.json')
    if ledger['active'] or ledger['used_seconds'] != end['used_seconds']:
        raise ValueError('Final GPU ledger differs')
    for path, sha in (reg['code'] | reg['source_sha256']).items():
        add_source(sources,path,sha)
    for path in sorted(root.glob('resume_*.json')):
        receipt = add_source(sources,path)
        if receipt['registration_sha256'] != end['registration_sha256']:
            raise ValueError('Resume receipt belongs to another registration')
    cohorts, diagnostics = {}, {}
    for key, entry in end['cohorts'].items():
        marker = Path(entry['path'])
        receipts = add_source(sources,marker,entry['sha256'])
        if key == 'goat_validation':
            for name, mapping in receipts.items():
                path,sha = next(iter(mapping.items()))
                data = add_source(sources,path,sha)
                request = add_source(sources,Path(path).with_name('request.json'))
                add_source(sources,request['best_path'],request['best_sha256'])
                diagnostics[name] = data['metrics']
            continue
        registry_path = marker.with_name('final_registry.json')
        registry = add_source(sources,registry_path,receipts['registry_sha256'])
        if set(receipts['evaluations']) != set(registry['fits']):
            raise ValueError('Cohort evaluation set differs from the registry')
        manifest = read(root/'manifests'/f'fold{registry["fold"]:02d}.json')
        fits, evaluations = {}, {}
        for name, fit in registry['fits'].items():
            path = Path(fit['report'])
            report = add_source(sources,path,fit['report_sha256'])
            if (len(report['history']) != 5 or report['parameters'] != report['trainable'] or
                    max(report['history'],key=lambda h:h['metrics']['score'])['epoch'] != report['chosen_epoch']):
                raise ValueError('Invalid fit audit or validation selection')
            for ckpt, row in report['checkpoints'].items():
                add_source(sources,path.with_name(ckpt+'.pt'),row['sha256'])
            add_source(sources,path.with_name('training_loss.csv'))
            fits[name] = dict(fit, result=report)
            row = receipts['evaluations'][name]
            eval_path = Path(row['path'])
            evaluation = add_source(sources,eval_path,row['sha256'])
            request_path = eval_path.with_name('request.json')
            request = add_source(sources,request_path)
            test = evaluation['metrics']['test']
            expected = {r['item'] for r in manifest['records'] if r['split']=='test'}
            if (request_path.stat().st_mtime_ns < registry_path.stat().st_mtime_ns or
                    evaluation['registry_sha256'] != receipts['registry_sha256'] or
                    request['registry_sha256'] != receipts['registry_sha256'] or
                    set(test['items']) != expected or test['pooled']['coverage'] != 1):
                raise ValueError('Invalid post-registry Test evaluation')
            evaluations[name] = evaluation['metrics']
            examples_path = eval_path.with_name('examples.json')
            if examples_path.exists():
                for entry in add_source(sources,examples_path).values():
                    add_source(sources,eval_path.with_name(entry['file']))
        cohorts[key] = dict(fits=fits,evaluations=evaluations,fold=registry['fold'])
    for path in [*root.glob('*/fold*/admission.json'), *root.glob('pilots/*/report.json')]:
        add_source(sources,path)
    return end,cohorts,diagnostics,sources


def values(row):
    return dict(row['macro'], ambiguous_tdr=row['position_diagnostic']['multiple_positions']['tdr'])


def pair(evaluations, name, before, after, role):
    result = {}
    for seed in SEEDS:
        a = values(evaluations[f'{name}_{before}_{seed}'][role])
        b = values(evaluations[f'{name}_{after}_{seed}'][role])
        result[seed] = {key:b[key]-a[key] if a[key] is not None and b[key] is not None else None for key in KEYS}
    return result


def mean(items):
    items = [item for item in items if item is not None]
    return float(np.mean(items)) if items else None


def delta_text(value):
    return 'н/д' if value is None else f'{value:+.4f}'


def draw_curves(fits, name, path):
    fig, axes = plt.subplots(2, 2, figsize=(11,5.6), layout='constrained')
    for key, fit in fits.items():
        if fit['model'] != name:
            continue
        kind, seed = fit['kind'],fit['seed']
        rows = fit['result']['history']
        epochs = [row['epoch'] for row in rows]
        trace = np.loadtxt(Path(fit['report']).with_name('training_loss.csv'),delimiter=',',ndmin=2)
        observed = {(int(e),int(b)):loss for e,b,_,loss in trace}
        series = ([mean([loss for (e,b),loss in observed.items() if e==epoch]) for epoch in epochs],
                  [r['metrics']['loss'] for r in rows], [r['metrics']['macro']['tab_f1'] for r in rows],
                  [r['metrics']['macro']['pitch_f1'] for r in rows])
        for ax, data in zip(axes.flat,series):
            ax.plot(epochs,data,color=PALETTE[kind],alpha=.45+.25*(seed-42),marker='o',label=f'{kind} · {seed}')
    for ax,title in zip(axes.flat,('Train loss','Validation loss','Validation Tab F1','Validation Pitch F1')):
        ax.set(title=title,xticks=range(1,6),xlabel='Эпоха')
        ax.grid(alpha=.22)
    axes[0,0].legend(fontsize=8,ncols=2)
    return save(fig,path)


def assemble(root,out):
    end,cohorts,diagnostics,sources = audit(root)
    prior = root.parent/'guitarset_e2e_20261110/final_report_v1/results.json'
    previous = add_source(sources,prior)['evaluations']
    goat_path = root.parents[1]/'goat/goat_e2e_20261109/final_report_v1/results.json'
    goat = add_source(sources,goat_path)['evaluations']
    out.mkdir(parents=True,exist_ok=False)
    transfer = {key:data for key,data in cohorts.items() if key.startswith('transfer/')}
    title = 'GuitarSet и GOAT · перенос, временной контекст и выбор позиции'
    pending = end['pending']
    fit_count = sum(len(row['fits']) for row in cohorts.values())
    status = f'Подтверждено {fit_count} из 75 обучений и столько же итоговых оценок.'
    pages = [
        page('summary',title,text(f'{ID} · {stamp()}. {status}'),
             text(f'Завершённые фолды переноса: {len(transfer)} из 5. Активный расход {end["used_seconds"]/3600:.2f} GPU-ч.'),
             text('Цель — проверить эффект Mamba на других гитаристах, отделить вклад временного контекста и улучшить выбор позиции при правильно распознанной высоте.'),
             text('Отложено по допуску: '+', '.join(pending) if pending else 'Все зарегистрированные серии завершены.')),
        page('protocol','Методика и словарь',
             text('Пять эпох. AdamW, LR 0,0003, WD 0, FP32, батч 16 окон, seed 42/43/44. Начальные общие веса и порядок батчей совпадают. Checkpoint выбран по Validation Tab F1, ранняя эпоха при равенстве. Test открыт после реестра каждой полной серии фолда.'),
             text('Tab F1 сравнивает струну и лад в кадре. Pitch F1 сравнивает высоты в кадре с учётом кратности. TDR — доля точных позиций среди совпавших высот. Exact Match требует совпадения всех струн кадра.')),
        page('architecture','Исходные архитектуры и контрольные ветви',
             figure(architecture(out/'architecture.png'),'В исследовании повторно обучались две архитектуры U-Net. TabCNN показана для контекста предыдущего этапа.',
                    'goat_stage/training/e2e_model.py',height=230),
             text('В контрольных ветвях общий каркас Mamba сохранён. Покадровая MLP имеет ширину 453. Временная свёртка использует ядра 5 и 15 с дилатацией 1 и 2, затем MLP шириной 450 и 445. Поле зрения — 33 кадра.')),
        page('data','Разбиение по исполнителям',
             text('GuitarSet mono mic, 16 кГц, STFT 2048, шаг 256, 256 Log-Mel полос. Вход — 33 кадра, выход — 17 центральных кадров по 6 струн и 26 классов. Лады 0–24, тишина 25. Дополненные цели исключены.'),
             text('GuitarSet: 357 записей, три записи в карантине, покрытие разметки Test 100%. Для каждого фолда отдельный Test-гитарист и 30 общих композиций между Train и Test. GOAT Validation использует только позиции с известными метками.')),
    ]
    pairs = {}
    overview = [['Архитектура','Покадровая','Mamba','Δ Tab F1','Пар с приростом']]
    for name in NAMES:
        if not transfer:
            break
        pooled = {}
        for kind in ('pointwise','mamba'):
            pooled[kind] = mean([
                mean([cohort['evaluations'][f'{name}_{kind}_{seed}']['test']['macro']['tab_f1'] for seed in SEEDS])
                for cohort in transfer.values()
            ])
        wins = sum(value['tab_f1'] > 0 for cohort in transfer.values()
                   for value in pair(cohort['evaluations'],name,'pointwise','mamba','test').values())
        overview.append([DISPLAY[name],fmt(pooled['pointwise']),fmt(pooled['mamba']),
                         delta_text(pooled['mamba']-pooled['pointwise']),f'{wins}/{len(transfer)*len(SEEDS)}'])
    if len(overview) > 1:
        pages[0]['blocks'] += (table(overview,root/'compute_complete.json'),)
    transfer_table = [['Модель / фолд','Δ Tab F1','Δ Pitch F1','Δ TDR','Δ Exact Match']]
    for name in NAMES:
        prefix = DISPLAY[name]
        for key, cohort in transfer.items():
            rows = pair(cohort['evaluations'],name,'pointwise','mamba','test')
            pairs[f'{key}/{name}'] = rows
            transfer_table.append([f'{prefix} · {key[-2:]}',*[delta_text(mean([r[k] for r in rows.values()])) for k in METRICS]])
        old = pair_without_diagnostic(previous,name)
        transfer_table.append([f'{prefix} · 00, исторический',*[delta_text(old[k]) for k in METRICS]])
    pages.append(page('results','Перенос на других гитаристов',
                      table(transfer_table,root/'compute_complete.json'),
                      text('В каждом фолде разница Mamba минус покадровая, усреднённая по seed. Фолд 00 показан отдельно.')))
    for name in NAMES:
        rows = [['Фолд / seed',*LABELS]]
        performer_rows = []
        for key in transfer:
            result = pairs[f'{key}/{name}']
            performer_rows.append({k:mean([r[k] for r in result.values()]) for k in KEYS})
            rows.extend([[f'{key[-2:]} / {seed}',*[delta_text(r[k]) for k in KEYS]] for seed,r in result.items()])
        if performer_rows:
            rows.append(['Среднее по гитаристам',*[delta_text(mean([r[k] for r in performer_rows])) for k in KEYS]])
            pages.append(page('results',f'{DISPLAY[name]} · парные разницы по seed',
                              table(rows,root/'compute_complete.json')))
    for key, cohort in transfer.items():
        folder = root/key
        for name in NAMES:
            path = draw_curves(cohort['fits'],name,out/f'{key[-2:]}_{name}_curves.png')
            pages.append(page('results',f'{DISPLAY[name]} · фолд {key[-2:]} · кривые',
                              figure(path,'Train loss усреднён по батчам эпохи. Цвет обозначает вариант.',folder/'final_registry.json')))
    if 'transfer/fold01' in transfer:
        folder = root/'transfer/fold01'
        for name in NAMES:
            result = activations(folder,name,out/f'{name}_activations.png')
            if result:
                path, item = result
                pages.append(page('results',f'{DISPLAY[name]} · активации',
                                  figure(path,f'Фрагмент {item["item"]}. Свёрточные карты усреднены по каналам.',folder/'final_registry.json')))
            for example,label in (('polyphonic','полифония'),('ambiguous','неоднозначная позиция')):
                result = examples(folder,name,out/f'{name}_{example}.png',example)
                if result:
                    path,item,errors = result
                    rows = [['Вариант','Пропуски','Ложные','Лад','Высота без позиции','Переходы'],
                            *[[kind,*r.values()] for kind,r in zip(('Покадровая','Mamba'),errors)]]
                    pages.append(page('results',f'{DISPLAY[name]} · {label}',
                                      figure(path,f'{item["item"]}, {item["frames"]*.016:.3f} с. Красный × обозначает ошибку.',
                                             folder/'final_registry.json',height=265),table(rows,folder/'final_registry.json')))
    extra = {}
    for series, comparisons, names in (
        ('controls',(('pointwise','mlp'),('mlp','conv'),('conv','mamba')),NAMES),
        ('position',(('mamba','position'),),(NAMES[1],)),
    ):
        if series+'/fold01' not in cohorts:
            continue
        anchor = transfer['transfer/fold01']
        cohort = cohorts[series+'/fold01']
        merged = anchor['evaluations'] | cohort['evaluations']
        fits = anchor['fits'] | cohort['fits']
        for name in names:
            rows = [['Пара / seed',*LABELS]]
            for before,after in comparisons:
                result = pair(merged,name,before,after,'test')
                extra[f'{series}/{name}/{after}_minus_{before}'] = result
                rows.extend([[f'{after} − {before} / {seed}',*[delta_text(r[k]) for k in KEYS]] for seed,r in result.items()])
                rows.append(['Среднее',*[delta_text(mean([r[k] for r in result.values()])) for k in KEYS]])
            pages.append(page('results',f'{DISPLAY[name]} · {series} · парные разницы',table(rows,root/series/'fold01/final_registry.json')))
            path = draw_curves(fits,name,out/f'{series}_{name}_curves.png')
            pages.append(page('results',f'{DISPLAY[name]} · {series} · кривые',
                              figure(path,'Во всех вариантах эпоху выбирали по Validation Tab F1.',root/series/'fold01/final_registry.json')))
    position_key = 'position/fold01'
    if position_key in cohorts:
        combined = transfer['transfer/fold01']['evaluations'] | cohorts[position_key]['evaluations']
        rows = [['Split / seed','Вариант','Цели','Пропуски высоты','Неверная позиция','TDR']]
        for role in ('val','test'):
            role_rows = [rows[0]]
            for seed in SEEDS:
                for kind,label in (('mamba','Mamba'),('position','Mamba + loss')):
                    d = combined[f'{NAMES[1]}_{kind}_{seed}'][role]['position_diagnostic']['multiple_positions']
                    role_rows.append([f'{role} / {seed}',label,d['references'],d['missed_pitch'],
                                      d['right_pitch_wrong_position'],fmt(d['tdr'])])
            pages.append(page('results',f'GuitarSet · {role} · неоднозначные высоты',
                              table(role_rows,root/'position/fold01/compute_complete.json'),
                              text('В знаменатель TDR входят цели, для которых предсказана верная высота. '
                                   'Унисонные цели учитываются отдельно.')))
    if diagnostics:
        rows = [['GOAT Validation','Тип позиции','Цели','Пропуск высоты','Верная высота, другая позиция','TDR']]
        labels = ('Одна','Несколько','Унисон')
        for key,result in diagnostics.items():
            for kind,label in zip(STRATA,labels):
                row = result['position_diagnostic'][kind]
                rows.append([key.replace('TruncatedFrequencyUNet_',''),label,row['references'],
                             row['missed_pitch'],row['right_pitch_wrong_position'],fmt(row['tdr'])])
        for start in range(1,len(rows),9):
            pages.append(page('results','GOAT Validation · ошибки позиции',
                              table([rows[0],*rows[start:start+9]],root/'goat_validation/compute_complete.json')))
    resources = {}
    for cohort in cohorts.values():
        for fit in cohort['fits'].values():
            resources.setdefault((fit['model'],fit['kind']),[]).append(fit['result'])
    costs = [['Модель','Вариант','Запусков','Параметры','Среднее, мин','Пик VRAM, ГиБ']]
    for (name,kind),runs in resources.items():
        costs.append([DISPLAY[name],kind,len(runs),runs[0]['parameters'],
                      f'{mean([r["elapsed_seconds"] for r in runs])/60:.2f}',
                      f'{max(r["peak_vram_bytes"] for r in runs)/2**30:.2f}'])
    interpretation = []
    for name in NAMES:
        key = f'controls/{name}/mamba_minus_conv'
        if key in extra:
            delta = mean([row['tab_f1'] for row in extra[key].values()])
            interpretation.append(text(f'{DISPLAY[name]}. Mamba минус свёртка на Test {delta:+.4f} Tab F1. '
                                       'Это сравнение относится к одному отложенному гитаристу.'))
    key = f'position/{NAMES[1]}/position_minus_mamba'
    if key in extra:
        delta_tdr = mean([row['ambiguous_tdr'] for row in extra[key].values()])
        delta_tab = mean([row['tab_f1'] for row in extra[key].values()])
        interpretation.append(text(f'Добавка к loss изменила TDR неоднозначных высот на {delta_text(delta_tdr)} '
                                   f'и общий Tab F1 на {delta_text(delta_tab)} на Test.'))
    pages.extend([
        page('cost','Ресурсы и допуск',table(costs,root/'gpu_budget_24h.json'),
             text(f'Всего {end["used_seconds"]/3600:.2f} GPU-ч. Лимит 24, допуск целого блока по прогнозу до 22.')),
        page('limitations','Интерпретация и ограничения',
             *interpretation,
             text('Единица оценки переноса — исполнитель. Seed измеряют вариативность оптимизации, а разные фолды используют пересекающиеся обучающие наборы. Общие композиции ограничивают вывод о новых произведениях.'),
             text('Контроли и loss проверяются на одном фолде. Позиционная диагностика использует только известные струны. При нулевом числе совпавших высот TDR не определён. Гипотеза о вкладе порядка кадров требует сравнения на новых исполнителях.'),
             text('В прежнем GOAT Test прирост Tab F1 у U-Net составил +0,0188, у Truncated U-Net −0,0033. Там всего три исполнения и маскированная разметка.')),
        page('sources','Источники и воспроизводимость',
             text('Индекс SHA-256, история всех обучений и парные результаты сохранены в results.json. Визуализации основаны на зарегистрированных оценках.')),
    ])
    data = dict(status=status,cohorts=cohorts,transfer_pairs=pairs,additional_pairs=extra,
                goat_validation=diagnostics,goat_historical={name:pair_without_diagnostic(goat,name) for name in NAMES},
                pending=pending,used_seconds=end['used_seconds'],sources=sources)
    (out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    render(dict(schema_version=1,kind='research',title=title,pages=pages,sources=list(sources),footer=ID),out)


def pair_without_diagnostic(rows,name):
    return {key:mean([rows[f'{name}_mamba_{s}']['test']['macro'][key]-
                      rows[f'{name}_pointwise_{s}']['test']['macro'][key] for s in SEEDS]) for key in METRICS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    root = Path(read(CONFIG)['data_root'])/'guitarset'/ID
    assemble(root,args.output)


if __name__ == '__main__':
    main()
