"""Scientific figures/PDFs for preparation, audio evidence and LR comparison."""
from pathlib import Path
from html import escape
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audio_utils import atomic_json_save


def pdf_report(folder, title, sections):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer, PageBreak
    from reportlab.lib.pagesizes import A4
    from PIL import Image as PILImage
    import pymupdf
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pdfmetrics.registerFont(TTFont('StageArial','C:/Windows/Fonts/arial.ttf'))
    pdfmetrics.registerFont(TTFont('StageBold','C:/Windows/Fonts/arialbd.ttf'))
    body=ParagraphStyle('body',fontName='StageArial',fontSize=11,leading=15,spaceAfter=9)
    head=ParagraphStyle('head',fontName='StageBold',fontSize=16,leading=20,spaceAfter=12)
    story=[]
    for index,section in enumerate(sections):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(escape(section['title']),head))
        for text in section.get('text',[]):
            story.append(Paragraph(escape(text),body))
        for path in section.get('images',[]):
            with PILImage.open(path) as im:
                w,h=im.size
            story.append(Image(str(path),width=504,height=504*h/w))
            story.append(Spacer(1,8))
    def footer(canvas,doc):
        canvas.setFont('StageArial',11)
        canvas.drawString(42,23,'GuitarTabs | '+title)
        canvas.drawRightString(A4[0]-42,23,str(doc.page))
    path=folder/'REPORT.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=36,bottomMargin=42).build(
        story,onFirstPage=footer,onLaterPages=footer)
    preview=folder/'pdf_preview';preview.mkdir(exist_ok=True)
    with pymupdf.open(path) as doc:
        sizes=[s['size'] for page in doc for block in page.get_text('dict')['blocks'] if 'lines' in block
               for line in block['lines'] for s in line['spans']]
        if min(sizes)<10.99:
            raise ValueError('PDF text below 11 pt')
        for index,page in enumerate(doc):
            page.get_pixmap().save(preview/f'page_{index+1:02d}.png')
        atomic_json_save(dict(pages=len(doc),minimum_text_pt=min(sizes),visual_review_pending=True),folder/'pdf_checks.json')
    atomic_json_save(sections,folder/'image_index.json')
    return path


def figure_style():
    plt.rcParams.update({'font.size':12,'axes.titlesize':12,'axes.labelsize':12,'legend.fontsize':12,
                         'xtick.labelsize':12,'ytick.labelsize':12,'font.family':'DejaVu Sans'})


def guitarset_report(folder, report):
    figure_style();folder=Path(folder)
    counts=np.array(report['counts'])
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    image=ax.imshow(counts/np.maximum(counts.sum(1,keepdims=True),1),aspect='auto',cmap='viridis')
    ax.set(xlabel='Лад; 25 = тишина',ylabel='Струна',yticks=range(6),yticklabels=range(6,0,-1))
    fig.colorbar(image,ax=ax,label='Доля кадров')
    chart=folder/'class_distribution.png';fig.savefig(chart,dpi=160);plt.close(fig)
    sections=[dict(title='GuitarSet: подготовка, не обучение',text=[
        f"Принятых записей: {len(report['records'])}; отклонённых/карантин: {len(report['rejected'])}; кадров: {report['total_frames']}.",
        'Полное декодирование WAV, сопоставление JAMS и Log-Mel. Время note_midi в секундах; струна взята из data_source 0..5, не из порядка аннотаций.',
        'Строй MIDI 40,45,50,55,59,64; округление floor(pitch+0.5); одинаковые перекрывающиеся лады объединены, конфликты отклонены.',
        'Train/Val/Test не назначены. Это подготовленные данные, не готовый честный benchmark. Обучение и оценка GuitarSet не запускались.',
        'Источник чисел: manifest.json; подписи и причины отказов: receipts/*.json. Лицензия данных CC BY 4.0.'],images=[str(chart)]),
        dict(title='Карантин и ограничения',text=[r['audio_path'].split('\\')[-1]+': '+r['reason'] for r in report['rejected']] or ['Отказы отсутствуют.'])]
    pdf_report(folder,'GuitarSet preparation',sections)


def audio_report(folder, cases):
    figure_style();folder=Path(folder)
    sections=[dict(title='Dev: аудио и ошибки',text=[
        'Использованы только сохранённые best-модели и Val. Агрегированные метрики не пересчитывались.',
        'Три закреплённых примера и первые найденные пропуск, ложная нота, неверный лад каждой модели. Порядок: путь трека, кадр, колонка струны.',
        'Фрагменты ±0,5 с ограничены границами аудио. Амплитуда и спектрограмма - свидетельства для прослушивания, не автоматический детектор истинного onset.',
        'Исходные WAV/FLAC и labels не изменены. Нельзя заключить, что все аннотированные ноты физически слышны.'],images=[])]
    html=['<!doctype html><meta charset="utf-8"><title>Dev audio evidence</title>',
          '<style>body{font:16px Arial;max-width:1000px;margin:24px auto}section{border-top:1px solid #ccc;padding:16px 0}img{max-width:100%}audio{width:100%}</style>',
          '<h1>Dev: аудио и ошибки</h1><p>Прослушивание и сравнение, не доказательство истинных onset.</p>']
    for i,case in enumerate(cases):
        fig,axes=plt.subplots(3,1,figsize=(7,5.3),layout='constrained')
        axes[0].plot(case['amplitude_times'],case['amplitude'],linewidth=.6)
        axes[0].set(xlabel='Время исходного аудио, с',ylabel='Амплитуда')
        axes[1].imshow(np.array(case['features']).T,aspect='auto',origin='lower',
                       extent=(case['times'][0],case['times'][-1],0,256))
        axes[1].set(xlabel='Время, с',ylabel='Mel-бин')
        target=np.array(case['targets'])
        axes[2].imshow(target.T,aspect='auto',vmin=0,vmax=25)
        axes[2].set(xlabel='Соседние кадры',ylabel='Струна',yticks=range(6),yticklabels=range(6,0,-1))
        for ax in axes[:2]:
            ax.axvline(case['center_seconds'],color='#c73333',linestyle='--')
            changes=np.flatnonzero((target[1:]!=target[:-1]).any(1))+1
            for pos in changes:
                ax.axvline(case['times'][pos],color='#555555',linewidth=.6,alpha=.4)
        path=folder/f'example_{i:02d}.png';fig.savefig(path,dpi=160);plt.close(fig)
        center=case['frames'].index(case['center_frame'])
        text=[case['group'],f"Центр: кадр {case['center_frame']}, {case['center_seconds']:.3f} с. Аудио: {Path(case['audio_path']).name}.",
              f"Тип: {case.get('error_kind','закреплённый пример')}; выбран моделью {case.get('selected_by','заранее')}. 25 означает тишину.",
              'Target (струны 6→1): '+str(case['targets'][center])]
        text += [name+': '+str(predictions[center]) for name,predictions in case['predictions'].items()]
        sections.append(dict(title=f'Пример {i+1}',text=text,images=[str(path)],source='examples.json'))
        html += ['<section><h2>'+escape(case['group'])+'</h2>',
                 '<audio controls preload="none" src="'+escape(Path(case['audio_path']).name,quote=True)+'"></audio>',
                 '<img src="'+path.name+'" alt="Amplitude and frames">',
                 '<pre>'+escape('\n'.join(text))+'</pre></section>']
        fig,axes=plt.subplots(5,1,figsize=(7,6.6),layout='constrained')
        fields=[('Разметка',case['targets'])]+list(case['predictions'].items())
        for ax,(name,values) in zip(axes,fields):
            ax.imshow(np.array(values).T,aspect='auto',vmin=0,vmax=25)
            ax.set(title=name,xlabel='Кадр',ylabel='Струна',yticks=[0,5],yticklabels=[6,1])
        pred=folder/f'predictions_{i:02d}.png';fig.savefig(pred,dpi=160);plt.close(fig)
        sections.append(dict(title=f'Пример {i+1}: прогнозы рядом с разметкой',text=['Класс 25 = тишина. Все численные значения соседних кадров сохранены в examples.json.'],images=[str(pred)],source='examples.json'))
    (folder/'listen.html').write_text('\n'.join(html),encoding='utf-8')
    pdf_report(folder,'Dev audio evidence',sections)


def lr_report(folder, result, baseline):
    figure_style();folder=Path(folder)
    sections=[dict(title='Dev: контроль learning rate',text=[
        'Новый lr=0,0003 против исходного 0,001. Четыре модели, новые веса seed 42, пять эпох, Adam, batch 256, FP32, прежние Train/Val и порядок sampler.',
        'Test и GuitarSet не использованы. Это один seed, не статистически устойчивый рейтинг. Источники: report.json, per_string.json, baseline report.json и initialization.json.'],images=[])]
    for new,old in zip(result['reports'],baseline['reports']):
        name=new['model']
        fig,axes=plt.subplots(2,1,figsize=(7,4.8),layout='constrained')
        for value,label,color in ((old,'LR=0.001','#246f9b'),(new,'LR=0.0003','#237a44')):
            x=[r['epoch']+1 for r in value['history']]
            axes[0].plot(x,[r['validation']['active_f1'] for r in value['history']],'o-',label=label,color=color)
            axes[1].plot(x,[r['validation']['loss'] for r in value['history']],'o-',color=color)
        axes[0].set(ylabel='Val active F1');axes[0].legend()
        axes[1].set(xlabel='Эпоха',ylabel='Val loss')
        path=folder/(name+'_lr_comparison.png');fig.savefig(path,dpi=160);plt.close(fig)
        text=[f"Best F1: исходный {old['best']['active_f1']:.4f}, новый {new['best']['active_f1']:.4f}; last: {old['last']['active_f1']:.4f} → {new['last']['active_f1']:.4f}.",
              'Время нового опыта, с: '+str(new['runtime']['phases']),
              f"Пик RAM {new['runtime']['peak_ram_bytes']/2**30:.2f} ГиБ; выделенные PyTorch VRAM {new['runtime']['peak_gpu_bytes']/2**20:.0f} МиБ."]
        sections.append(dict(title=name,text=text,images=[str(path)],source='report.json'))
        metrics=result['per_string'][name+'_best']
        counts=metrics['aggregate']
        rows=[f"Струна {s['string']}: P={s['precision']:.4f}, R={s['recall']:.4f}, F1={s['active_f1']:.4f}, accuracy(active)={s['non_silent_accuracy']:.4f}." for s in metrics['strings']]
        rows += [f"Пропуски {counts['missed_note']}, ложные ноты {counts['false_note']}, неверные лады {counts['wrong_fret']}. Неверный лад даёт FP и FN."]
        sections.append(dict(title=name+': ошибки по струнам',text=rows,images=[],source='per_string.json'))
    pdf_report(folder,'LR control',sections)
