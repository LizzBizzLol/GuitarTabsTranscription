"""Six-architecture, matched-condition Dev comparison and exposed external results."""
import json
from pathlib import Path

from audio_utils import atomic_json_save
from next_stage_report import pdf_report
from process_monitor import read_json_snapshot

LABELS = dict(TabCNNBaseline='Baseline',FullFrequencyUNet='Full U-Net',
              TruncatedFrequencyUNet='Truncated',AdditiveFrequencyEncoder='Additive',
              FrequencyUNetPlusPlus='U-Net++',FrequencyLinkNet='LinkNet')


def comparison_data(folder, config, final):
    root = Path(config['root'])
    reference = root/'dev'/'experiments'/config['reference_experiment']
    old = read_json_snapshot(reference/'report.json')
    wd = read_json_snapshot(root/'dev'/'experiments'/config['wd_reference_experiment']/'report.json')
    external_old = read_json_snapshot(root/'guitarset'/'evaluations'/config['guitarset_reference']/'report.json')
    external_new = read_json_snapshot(Path(final['guitarset_evaluation'])/'report.json')
    external = {r['variant']['model']:r['metrics'] for r in external_old['variants'] if r['variant']['id'].endswith('_lr')}
    external.update({r['variant']['model']:r['metrics'] for r in external_new['variants']})
    per_string = read_json_snapshot(reference/'per_string.json') | final['per_string']
    rows = old['reports'] + final['reports']
    if len(rows) != 6 or len({r['model'] for r in rows}) != 6 or any(len(r['history'])!=5 for r in rows):
        raise ValueError('Six distinct completed five-epoch matched-condition runs required')
    for row in rows:
        if row.get('learning_rate') != .0003:
            raise ValueError('Cannot merge different LR regimes into primary comparison')
        if row['model'] not in external:
            raise ValueError('Missing external model result')
    return dict(models=rows,weight_decay_reference=wd['reports'],external=external,per_string=per_string,
                cohort=dict(seed=42,lr=.0003,weight_decay=0,epochs=5,train_frames=1572472,val_frames=200261),
                sources=dict(new_experiment=str(folder/'report.json'),reference=str(reference/'report.json'),
                             external_new=str(Path(final['guitarset_evaluation'])/'report.json'),
                             external_reference=str(root/'guitarset'/'evaluations'/config['guitarset_reference']/'report.json')))


def export_comparison(folder, config, final):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder = Path(folder)
    data = comparison_data(folder,config,final)
    atomic_json_save(data,folder/'comparison.json')
    plt.rcParams.update({'font.size':11,'axes.titlesize':11,'axes.labelsize':11,
                         'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11})
    rows = data['models']
    sections = []
    intro = ['Шесть 1D-моделей: одинаковые Dev Train/Val, seed42, Adam LR=0.0003, WD=0, пять эпох, batch256 FP32, context1, silence_weight=0.1. Без scheduler, AMP и early stopping.',
             'Train: 1572472 кадра; Val: 200261. U-Net++ и LinkNet обучены с новых весов, не из пилотов. Best выбран только по Dev Val active F1; last завершил пять эпох.',
             'Ниже: last F1; best F1 (эпоха); GuitarSet F1 [95% CI]. Это разные наборы, не повторная оценка одного Test.']
    for r in rows:
        e = data['external'][r['model']]
        intro.append(f"{LABELS[r['model']]}: {r['last']['active_f1']:.4f}; {r['best']['active_f1']:.4f} (эпоха {r['best_epoch']}); {e['aggregate']['active_f1']:.4f} [{e['active_f1_ci95'][0]:.4f}; {e['active_f1_ci95'][1]:.4f}].")
    intro += ['GuitarSet: 357 реальных записей,680553 кадра, три карантинные исключены; без дообучения. Общие bootstrap-выборки:1000 повторов по30 композиционным группам, seed42. Это не неопределённость нескольких train seed.',
              'GuitarSet уже исследован и не является нетронутым набором для последующего подбора. Один seed не доказывает устойчивое превосходство архитектуры. SynthTab Test не открыт.']
    sections.append(dict(title='Шесть архитектур: итог Dev и GuitarSet',text=intro))
    fig, axes = plt.subplots(3,1,figsize=(7,5.7),layout='constrained')
    for r in rows:
        history = r['history']; x = [h['epoch']+1 for h in history]
        values = ([h['train_loss'] for h in history],[h['validation']['loss'] for h in history],
                  [h['validation']['active_f1'] for h in history])
        for ax,y in zip(axes,values):
            ax.plot(x,y,'o-',markersize=3,label=LABELS[r['model']])
    for ax,label in zip(axes,('Train loss','Val loss','Val active F1')):
        ax.set(xlabel='Epoch',ylabel=label,xticks=range(1,6))
    axes[-1].set_ylim(0,1)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3)
    chart = folder/'six_model_curves.png';fig.savefig(chart,dpi=160);plt.close(fig)
    timing = ['Все точки взяты из сохранённых историй; отсутствующие эпохи не достраиваются. Время ниже - накопленные измеренные фазы, не первоначальный прогноз.']
    for r in rows:
        phases = r['runtime']['phases']
        timing.append(f"{LABELS[r['model']]}: Train {phases.get('training',0)/3600:.2f}ч, Val {phases.get('validation',0)/60:.1f}мин, checkpoint {phases.get('checkpoint',0):.1f}с, экспорт {phases.get('export',0):.1f}с.")
    sections.append(dict(title='Фактические кривые пяти эпох',text=timing,images=[str(chart)]))
    matrix = np.array([[s['active_f1'] for s in data['per_string'][r['model']+'_best']['strings']] for r in rows])
    fig,ax = plt.subplots(figsize=(7,4),layout='constrained')
    im = ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set(xticks=range(6),xticklabels=range(6,0,-1),yticks=range(6),yticklabels=[LABELS[r['model']] for r in rows],xlabel='Струна')
    for i in range(6):
        for j in range(6):
            ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<.45 else 'black',fontsize=11)
    fig.colorbar(im,ax=ax,label='Dev Val active F1')
    chart = folder/'six_model_per_string.png';fig.savefig(chart,dpi=160);plt.close(fig)
    errors = ['Best: пострунные F1 на полном Dev Val. Полные precision/recall, confusion matrices и распределения доступны в comparison.json и per_string.json.']
    for r in rows:
        c = data['per_string'][r['model']+'_best']['aggregate']
        errors.append(f"{LABELS[r['model']]}: пропуск {c['missed_note']}, ложная нота {c['false_note']}, неверный лад {c['wrong_fret']}.")
    sections.append(dict(title='Ошибки по струнам: полный Dev Val',text=errors,images=[str(chart)]))
    wd = ['Отдельный контроль регуляризации: прежние четыре модели с Adam WD=0.0001, остальные условия те же. Эти строки не включены в основной рейтинг шести архитектур без WD.']
    wd += [f"{LABELS[r['model']]}: best Dev F1={r['best']['active_f1']:.4f}, last={r['last']['active_f1']:.4f}, эпоха best={r['best_epoch']}." for r in data['weight_decay_reference']]
    wd += ['CPU-аудит проверяет checkpoint и бюджеты. Повторный Dev Val inference сверяет сохранённые метрики; внешняя оценка не выполняет optimizer steps.',
           'В каждой новой модели/artifacts сохранены фактические step loss, кривые и одинаковые Val feature maps до обучения и после каждой эпохи. Карты являются активациями, а не доказанными детекторами нот.',
           'Сырые числа и источники: comparison.json, audit.json, experiment.json, report.json и artifact_index.json. Реальные аудио и ошибки GuitarSet открываются через listen.html в каталоге внешней оценки.']
    sections.append(dict(title='Регуляризация и ограничения',text=wd))
    external = Path(final['guitarset_evaluation'])
    for r in final['reports']:
        base = external/(r['model']+'_lr')/'examples'
        cases = read_json_snapshot(base/'examples.json')
        case = cases[0]
        sections.append(dict(title=LABELS[r['model']]+': один фиксированный GuitarSet-пример',text=[
            f"Одинаковый заранее закреплённый пример; кадр {case['center_frame']}, время {case['center_seconds']:.3f}с. Best выбран по Dev, не по GuitarSet.",
            'Амплитуда, Log-Mel, разметка и прогноз. Это внешний пример, не доказательство слышимости каждой аннотированной ноты. Другие примеры и первые категории ошибок сохранены рядом с аудио.'],images=[str(base/'case_00.png')]))
    pdf_report(folder,'Six architecture comparison',sections)
    (folder/'SUMMARY.md').write_text('# Сравнение шести архитектур\n\n'+'\n\n'.join(intro+timing+wd)+'\n',encoding='utf-8')
    files = [dict(path=str(p),source='model/artifacts/curves.json or checkpoint/export; see experiment.json') for p in sorted(folder.glob('*/artifacts/*.png'))]
    files += [dict(path=str(p),source='GuitarSet examples.json and frozen checkpoint') for p in sorted(external.glob('*/examples/*')) if p.suffix in ('.png','.wav')]
    atomic_json_save(dict(sources=data['sources'],figures=files,external_listen=str(external/'listen.html'),
                         pdf='REPORT.pdf',preview='pdf_preview',review='pdf_checks.json'),folder/'artifact_index.json')
