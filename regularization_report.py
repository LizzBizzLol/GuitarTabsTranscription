"""CPU report comparing fixed-LR runs with/without coupled Adam weight decay."""
from pathlib import Path
from next_stage_report import figure_style, pdf_report, plt


def regularization_report(folder, result, reference):
    folder=Path(folder);figure_style()
    sections=[dict(title='Dev: контроль регуляризации',text=[
        'Adam weight_decay=0,0001 против 0 при одинаковом lr=0,0003. Четыре модели, новые одинаковые начальные веса seed42, по пять эпох, batch256, FP32, context1, silence_weight=0,1. Остальные условия не менялись.',
        'Это обычный Adam с coupled L2 penalty, не AdamW и не новая dropout-архитектура. Источник: конфигурация и optimizer state каждого checkpoint.',
        'Test/GuitarSet не использованы. Один seed и пять эпох не доказывают устойчивое превосходство. Критерий best прежний: Val active F1. Источники: report.json, per_string.json, initialization.json и завершенный отчет предыдущего LR-опыта.',
        'Feature maps и реальные step loss находятся в artifacts каждой модели. Пропущенные точки не восстанавливаются предположениями. Полный индекс секций и PNG: image_index.json.'
    ],images=[])]
    for new,old in zip(result['reports'],reference['reports']):
        if new['model']!=old['model'] or len(new['history'])!=5 or len(old['history'])!=5:
            raise ValueError('Comparable completed five-epoch histories required')
        if new['initial_state_sha256']!=old['initial_state_sha256']:
            raise ValueError('Comparison has different initial weights')
        name=new['model'];fig,axes=plt.subplots(3,1,figsize=(7,5.8),layout='constrained')
        for value,label,color in ((old,'WD=0','#246f9b'),(new,'WD=0.0001','#237a44')):
            x=[r['epoch']+1 for r in value['history']]
            axes[0].plot(x,[r['train_loss'] for r in value['history']],'o-',label=label,color=color)
            axes[1].plot(x,[r['validation']['loss'] for r in value['history']],'o-',color=color)
            axes[2].plot(x,[r['validation']['active_f1'] for r in value['history']],'o-',color=color)
        axes[0].set(ylabel='Train loss');axes[0].legend()
        axes[1].set(ylabel='Val loss');axes[2].set(xlabel='Эпоха',ylabel='Val active F1')
        path=folder/(name+'_wd_comparison.png');fig.savefig(path,dpi=160);plt.close(fig)
        sections.append(dict(title=name,text=[
            f"Best F1: без WD {old['best']['active_f1']:.4f}, с WD {new['best']['active_f1']:.4f}; last: {old['last']['active_f1']:.4f} → {new['last']['active_f1']:.4f}.",
            'Время по фазам, с: '+str(new['runtime']['phases']),
            f"Пик RAM {new['runtime']['peak_ram_bytes']/2**30:.2f} ГиБ; PyTorch VRAM {new['runtime']['peak_gpu_bytes']/2**20:.0f} МиБ."
        ],images=[str(path)],source='report.json'))
        rows=[]
        for kind in ('best','last'):
            metrics=result['per_string'][name+'_'+kind];baseline=reference['per_string'][name+'_'+kind]
            for a,b in zip(metrics['strings'],baseline['strings']):
                rows.append(f"{kind}, струна {a['string']}: F1 {b['active_f1']:.4f} → {a['active_f1']:.4f}, P={a['precision']:.4f}, R={a['recall']:.4f}, accuracy(active)={a['non_silent_accuracy']:.4f}.")
            counts=metrics['aggregate']
            rows.append(f"{kind}: пропуски {counts['missed_note']}, ложные ноты {counts['false_note']}, неверный лад {counts['wrong_fret']}. Неверный лад учитывается как FP и FN.")
        sections.append(dict(title=name+': ошибки по струнам',text=rows,images=[],source='per_string.json'))
    pdf_report(folder,'Weight decay control',sections)
