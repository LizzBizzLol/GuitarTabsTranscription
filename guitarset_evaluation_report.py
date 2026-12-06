"""Agg images, listenable evidence and a short external-domain PDF."""
from html import escape
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audio_utils import atomic_json_save
from next_stage_report import pdf_report


def style():
    plt.rcParams.update({'font.size':11,'axes.titlesize':11,'axes.labelsize':11,'xtick.labelsize':11,
                         'ytick.labelsize':11,'legend.fontsize':11,'font.family':'DejaVu Sans'})


def example_plot(case,path,title):
    style();fig,axes=plt.subplots(4,1,figsize=(7,5.8),layout='constrained')
    axes[0].plot(case['amplitude_times'],case['amplitude'],linewidth=.6)
    axes[0].axvline(case['center_seconds'],color='#bc3d52',linestyle='--')
    axes[0].set(ylabel='Амплитуда',title=title+' | '+case['category'])
    extent=[case['times'][0],case['times'][-1]+.016,0,256]
    axes[1].imshow(np.asarray(case['features']).T,origin='lower',aspect='auto',extent=extent)
    axes[1].set(ylabel='Mel-бин')
    for ax,values,label in ((axes[2],case['targets'],'Разметка'),(axes[3],case['predictions']['model'],'Прогноз')):
        ax.imshow(np.asarray(values).T,aspect='auto',vmin=0,vmax=25,extent=[extent[0],extent[1],6.5,.5])
        ax.set(ylabel=label,yticks=[1,6],yticklabels=[6,1])
        ax.axvline(case['center_seconds'],color='#bc3d52',linestyle='--')
    axes[3].set_xlabel('Время исходного аудио, с; класс 25 = тишина')
    fig.savefig(path,dpi=160);plt.close(fig)


def feature_plot(maps,path,title,definition):
    style();fig,axes=plt.subplots(2,1,figsize=(7,4.5),layout='constrained')
    for ax,(name,value) in zip(axes,maps.items()):
        image=ax.imshow(value[0].numpy(),origin='lower',aspect='auto')
        ax.set(title=f"{title}: {name}; кадр {definition['frame']}",xlabel='Частотная позиция карты (не точные Гц)',ylabel='Канал')
        fig.colorbar(image,ax=ax,label='Активация')
    fig.savefig(path,dpi=160);plt.close(fig)


def listen_index(folder,cases):
    lines=['<!doctype html><meta charset="utf-8"><title>GuitarSet: аудио и прогнозы</title>',
           '<h1>Внешняя оценка GuitarSet</h1><p>Замороженная модель. Класс 25 — тишина. Активации не доказывают выделение тоник или обертонов.</p>']
    for i,case in enumerate(cases):
        lines += [f'<h2>{escape(case["category"])} · {escape(case["group"])}, кадр {case["frame"]}</h2>',
                  f'<audio controls preload="none" src="case_{i:02d}.wav"></audio>',
                  f'<p><img style="max-width:100%" src="case_{i:02d}.png" alt="Audio, input, targets and prediction"></p>']
        if (folder/f'features_{i:02d}.png').exists():
            lines.append(f'<p><img style="max-width:100%" src="features_{i:02d}.png" alt="Feature activations, not proven note detectors"></p>')
    (folder/'listen.html').write_text('\n'.join(lines),encoding='utf-8')


def fixed_comparison(folder,variants,examples,path):
    style();fig,axes=plt.subplots(5,1,figsize=(7,5.9),layout='constrained')
    first=examples[variants[0]['variant']['id']][0]
    for ax,(title,values) in zip(axes,[('Разметка',first['targets'])]+[(row['variant']['model'],examples[row['variant']['id']][0]['predictions']['model']) for row in variants]):
        ax.imshow(np.array(values).T,aspect='auto',vmin=0,vmax=25)
        ax.set(title=title,ylabel='Струна',yticks=[0,5],yticklabels=[6,1])
        ax.axvline(first['frames'].index(first['frame']),color='#bc3d52',linestyle='--')
    axes[-1].set_xlabel('Соседние кадры; класс 25 = тишина')
    fig.savefig(path,dpi=160);plt.close(fig)


def evaluation_report(folder,result,examples):
    style();variants=result['variants'];sections=[]
    texts=[
        'Восемь best-checkpoint заранее выбраны по SynthTab Dev Val. Четыре архитектуры, LR=0.0003 без WD и с Adam WD=0.0001. Ни обучения, ни подбора параметров на GuitarSet, ни SynthTab Test.',
        f"GuitarSet mono-mic: {result['tracks']} записей, {result['frames']} кадров; три записи в карантине. CUDA FP32, batch256, context1, num_workers0, строгая детерминированность. Струны 6→1; лады0–24, тишина25.",
        'Далее: Dev Val F1 → GuitarSet pooled active F1 [95% CI]; loss, macro F1 по трекам. CI: 1000 bootstrap-повторов по 30 композиционным группам, seed42; одинаковые выборки для всех вариантов. Это неопределенность внешнего набора, не повторных обучений.'
    ]
    for row in variants:
        v,m=row['variant'],row['metrics'];lo,hi=m['active_f1_ci95']
        texts.append(f"{v['model']} | {'WD' if v['id'].endswith('_wd') else 'без WD'}: {v['dev_f1']:.4f} → {m['aggregate']['active_f1']:.4f} [{lo:.4f}; {hi:.4f}]; loss={m['loss']:.3f}, macro={m['macro_track_active_f1']:.4f}.")
    texts += ['Метрики разных корпусов нельзя напрямую трактовать как ухудшение на одном и том же Test. Pooled F1 считается по суммарным TP/FP/FN, macro — среднее F1 записей. Неверный звучащий лад дает FP и FN.',
              'Оценка исследовательская: после просмотра GuitarSet уже не является нетронутой проверкой для дальнейшего подбора. Один train seed не доказывает превосходство архитектуры.']
    sections.append(dict(title='GuitarSet: внешний перенос',text=texts,images=[],source='report.json'))
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    values=np.array([[s['active_f1'] for s in row['metrics']['strings']] for row in variants])
    image=ax.imshow(values,aspect='auto',vmin=0,vmax=max(.01,float(values.max())),cmap='viridis')
    ax.set(xticks=range(6),xticklabels=range(6,0,-1),xlabel='Струна',yticks=range(8),
           yticklabels=[r['variant']['model'].replace('Frequency','').replace('Encoder','')+(' WD' if r['variant']['id'].endswith('_wd') else ' LR') for r in variants])
    for i in range(8):
        for j in range(6):
            ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if values[i,j]<values.max()*.55 else 'black',fontsize=11)
    fig.colorbar(image,ax=ax,label='Active F1');path=folder/'per_string_f1.png';fig.savefig(path,dpi=160);plt.close(fig)
    lines=['Матрица: pooled active F1 отдельно по каждой струне. Полные precision/recall, accuracy звучащих targets, confusion matrices 26×26 и группы по исполнителю/композиции/comp-solo находятся в result.json каждого варианта.']
    for row in variants:
        v,m=row['variant'],row['metrics'];a=m['aggregate']
        lines.append(f"{v['model']} {'WD' if v['id'].endswith('_wd') else 'LR'}: пропуски {a['missed_note']}, ложные {a['false_note']}, неверный лад {a['wrong_fret']}; тишина прогноз/эталон {m['pred_silence_ratio']:.3f}/{m['ref_silence_ratio']:.3f}.")
    lines.append('Названия и метаданные проверены только против SynthTab Train/Val: точных нормализованных совпадений '+str(len(result['composition_audit']['normalized_exact_matches']))+'. GuitarSet использует ID упражнений; отсутствие равных названий не доказывает независимость музыкального материала. Подробности: composition_audit.json.')
    sections.append(dict(title='Ошибки по струнам',text=lines,images=[str(path)],source='*/result.json'))
    for offset,regime in ((0,'без WD'),(1,'с WD')):
        group=variants[offset::2];path=folder/f'fixed_comparison_{offset}.png'
        fixed_comparison(folder,group,examples,path)
        case=examples[group[0]['variant']['id']][0]
        sections.append(dict(title='Один закрепленный пример: '+regime,text=[
            f"{case['group']}, кадр {case['frame']}, время {case['center_seconds']:.3f} с. Один и тот же пример выбран до inference, не по качеству прогноза.",
            'Дополнительно сохранены одинаковые примеры исполнителей00/02/04, первые пропуски/ложные ноты/неверные лады каждого варианта и аудио ±0,5с. listen.html ведет к аудио и картинкам; features_*.png — настоящие активации первых/глубоких слоев, не доказанные детекторы нот.'
        ],images=[str(path)],source='*/examples/examples.json'))
    pdf_report(folder,'GuitarSet external evaluation',sections)
    links=['<!doctype html><meta charset="utf-8"><title>GuitarSet: восемь вариантов</title><h1>GuitarSet: восемь замороженных вариантов</h1>']
    for row in variants:
        key=row['variant']['id']
        links.append(f'<p><a href="{key}/examples/listen.html">{escape(key)}</a></p>')
    (folder/'listen.html').write_text('\n'.join(links),encoding='utf-8')
    (folder/'SUMMARY.md').write_text('\n\n'.join(texts),encoding='utf-8')
