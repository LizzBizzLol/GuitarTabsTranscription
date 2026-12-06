"""Source-indexed stage reports for the registered real-audio comparison."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audio_utils import atomic_json_save
from next_stage_report import pdf_report

def stage_report(folder,result,seconds):
    folder=Path(folder)
    title=folder.name
    text=[f'Этап: {title}. Завершён: {result.get("complete",False)}. Накопленный бюджет GPU-этапов: {seconds/3600:.2f}/30ч.',
          'Adam LR=.0003 WD0, batch256 FP32, context1, silence_weight=.1; строгая детерминированность. Источники чисел - report.json данного этапа и закреплённая identity.json родителя.',
          'SynthTab Test - однократная оценка заранее выбранных Dev-best. GuitarSet-transfer - перенос без обучения; GuitarSet CV - отдельное обучение на реальных записях. Эти три режима нельзя смешивать в один рейтинг.']
    sections=[];images=[]
    plt.rcParams.update({'font.size':11,'axes.labelsize':11,'legend.fontsize':11,'xtick.labelsize':11,'ytick.labelsize':11})
    if 'variants' in result:
        rows=result['variants'];values=[r['metrics']['aggregate']['active_f1'] for r in rows]
        for r,v in zip(rows,values):text.append(f"{r['variant']['id']}: F1={v:.4f}, loss={r['metrics']['loss']:.4f}, кадров={r['metrics']['frames']}.")
        # Six entries/page keep source identifiers legible at11pt.
        intro=text[:3]
        for start in range(0,len(rows),6):
            section=dict(title=title+f' | варианты {start+1}–{min(start+6,len(rows))}',text=intro+text[3+start:3+start+6])
            fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
            labels=[r['variant']['id'].replace('Frequency','').replace('Encoder','').replace('TabCNN','') for r in rows[start:start+6]]
            ax.barh(range(len(labels)),values[start:start+6]);ax.set(yticks=range(len(labels)),yticklabels=labels,xlim=(0,1),xlabel='Active F1')
            path=folder/f'metrics_{start:02d}.png';fig.savefig(path,dpi=160);plt.close(fig)
            section['images']=[str(path)];sections.append(section);images.append(str(path))
    else:
        if 'forecast_seconds' in result:
            text += [f"Прогноз полной очереди36 обучений и оценки: {result['forecast_seconds']/3600:.2f}ч. Допуск с резервом3ч: {result['fits_budget']}.",
                     'Это экстраполяция коротких пилотов, не обещание срока. Пилотные веса не используются для основного обучения.']
        summary=result.get('summary',result.get('primary'))
        if isinstance(summary,dict) and 'models' in summary:
            for name,row in sorted(summary['models'].items(),key=lambda p:p[1]['macro_performer_f1'],reverse=True):
                text.append(f"{name}: средний F1 по исполнителям={row['macro_performer_f1']:.4f}, bootstrap95% [{row['ci95'][0]:.4f};{row['ci95'][1]:.4f}].")
                text.append('Исполнители00–05: '+', '.join(f'{v:.4f}' for v in row['performer_f1'])+'.')
            text += ['Главный критерий - среднее F1 шести исключённых исполнителей. Композиции повторяются; перенос на новые произведения этим не доказан.',
                     'Шесть исполнителей и один seed обучения: интервалы не заменяют повторные обучения. Парные разности и одинаковые bootstrap-выборки сохранены в JSON.']
        sections=[dict(title=title,text=text)]
    sections.append(dict(title='Оговорки, примеры и источники',text=[
        'Карантинные записи не исправлялись и не включались. Точные дубликаты, пересекающие части CV, исключаются целыми компонентами только из данного fold. Composition IDs сохраняются.',
        'Best выбран только по Val. Наружные GuitarSet folds оцениваются после закрепления всех36 best-checkpoint; по их результатам последующие модели не перенастраиваются.',
        'Ошибки по струнам, precision/recall, confusion matrices, пропуски, ложные ноты и неверные лады сохраняются в report.json и per-track receipts. Примеры PNG/WAV и listen.html лежат в examples каждого оценённого варианта.',
        'Карты слоёв - активации, не доказанные детекторы нот. Истинную слышимость аннотированной ноты нельзя автоматически вывести из картинки.',
        'Графики строятся только из сохранённых чисел. Недостающие задания/эпохи не достраиваются. Пауза/выключение не входят в бюджет активных GPU-этапов.',
        'Индекс: sources.json, report.json, PNG и pdf_preview. Все страницы PDF требуют визуальной проверки агентом после экспорта; флаг проверки не выставляется автоматически.']))
    pdf_report(folder,'Weekly real audio',sections)
    (folder/'REPORT.md').write_text('\n\n'.join('# '+s['title']+'\n\n'+'\n\n'.join(s['text']) for s in sections),encoding='utf-8')
    atomic_json_save(dict(report='report.json',figures=images,preview='pdf_preview',pdf='REPORT.pdf',
                         checkpoint_sources='parent identity.json or frozen_outer_checkpoints.json',visual_review_pending=True),folder/'sources.json')
