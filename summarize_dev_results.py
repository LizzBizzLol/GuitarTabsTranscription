"""Read-only CPU audit and compact, reproducible report for three Dev controls."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import math
from pathlib import Path

import torch

from audio_utils import atomic_json_save, file_identity
from dev_diagnostics import checkpoint_model, confusion_metrics
from experiment_runner import MODEL_ORDER, stage_logs
from packed_dataset import sha256
from process_monitor import Monitor, read_json_snapshot, require_space

IDS=('dev_fp32_seed42_20261012','dev_lr0003_seed42_20261014-2338','dev_wd0001_seed42_20261015-night')
LABELS=('LR=0.001','LR=0.0003','LR=0.0003 + WD=0.0001')
NAMES=('Baseline','Full U-Net','Truncated U-Net','Additive')


def close(a,b):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12):
        raise ValueError(f'Metric mismatch: {a} != {b}')


def audit(root,monitor):
    experiments=root/'dev'/'experiments';reports=[];rows=[];sources={}
    monitor.update(total=24,unit='checkpoints',phase='CPU checkpoint and confusion audit')
    for index,identifier in enumerate(IDS):
        folder=experiments/identifier
        report=read_json_snapshot(folder/'report.json');metadata=read_json_snapshot(folder/'experiment.json')
        if not report['complete'] or [r['model'] for r in report['reports']]!=list(MODEL_ORDER):
            raise ValueError('Incomplete experiment: '+identifier)
        sources[str(folder/'report.json')]=sha256(folder/'report.json')
        signatures=metadata['signatures']
        if reports and signatures!=reports[0]['signatures']:
            raise ValueError('Experiments used different datasets')
        per=read_json_snapshot(folder/'per_string.json') if index else {
            name+'_'+kind:read_json_snapshot(root/'dev'/'diagnostics'/'valya_20261014'/f'{name}_{kind}.json')['metrics']
            for name in MODEL_ORDER for kind in ('best','last')}
        reports.append(dict(id=identifier,label=LABELS[index],report=report,signatures=signatures))
        if index:
            sources[str(folder/'per_string.json')]=sha256(folder/'per_string.json')
        else:
            for name in MODEL_ORDER:
                for kind in ('best','last'):
                    path=root/'dev'/'diagnostics'/'valya_20261014'/f'{name}_{kind}.json'
                    sources[str(path)]=sha256(path)
        for item in report['reports']:
            if not item['complete'] or len(item['history'])!=5 or [h['epoch'] for h in item['history']]!=list(range(5)):
                raise ValueError('Expected five completed epochs')
            expected_best=max(h['validation']['active_f1'] for h in item['history'])
            close(expected_best,item['best']['active_f1'])
            close(item['last']['active_f1'],item['history'][-1]['validation']['active_f1'])
            for kind in ('best','last'):
                if monitor.stopping():
                    raise InterruptedError('Summary stopped')
                path=folder/item['model']/f'{kind}_checkpoint.pt';before=sha256(path)
                model,state=checkpoint_model(path,item['model'],signatures,kind=='last')
                lr=.001 if index==0 else .0003;wd=.0001 if index==2 else 0.
                optimizer=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
                optimizer.load_state_dict(state['optimizer_state_dict'])
                if any(group['lr']!=lr or group['weight_decay']!=wd for group in optimizer.param_groups):
                    raise ValueError('Unexpected optimizer settings')
                for values in optimizer.state.values():
                    if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in values.values()):
                        raise ValueError('Nonfinite optimizer state')
                if kind=='last' and (state['global_step']!=30715 or state['epoch']!=5):
                    raise ValueError('Unexpected completed training budget')
                metrics=per[item['model']+'_'+kind];recomputed=confusion_metrics(metrics['confusion'])
                if recomputed['aggregate']!=metrics['aggregate'] or recomputed['strings']!=metrics['strings']:
                    raise ValueError('Saved confusion metrics disagree')
                confusion=torch.as_tensor(metrics['confusion'])
                if not torch.equal(confusion.sum((1,2)),torch.full((6,),200261)):
                    raise ValueError('Evaluation did not cover the complete Val')
                close(metrics['aggregate']['active_f1'],item[kind]['active_f1'])
                close(metrics['loss'],state['history'][-1]['validation']['loss'])
                if sha256(path)!=before:
                    raise ValueError('Checkpoint changed during read-only audit')
                rows.append(dict(experiment=identifier,model=item['model'],kind=kind,epoch=state['epoch'],
                                 step=state['global_step'],sha256=before,metrics=metrics['aggregate']))
                sources[str(path)]=before
                monitor.update(completed=len(rows),current_file=str(path))
                del optimizer,model,state
    for i in range(4):
        a=reports[1]['report']['reports'][i];b=reports[2]['report']['reports'][i]
        if a['initial_state_sha256']!=b['initial_state_sha256']:
            raise ValueError('LR/WD controls had different initial weights')
    queued=read_json_snapshot(experiments/IDS[2]/'queued.json')
    if sha256(root/'dev'/'prepared'/'manifest.json')!=queued['source_manifest']:
        raise ValueError('Current manifest changed')
    for split,value in queued['packed'].items():
        if sha256(root/'dev'/'packed'/split/'manifest.json')!=value:
            raise ValueError('Current packed manifest changed')
    for name,value in queued['code'].items():
        if sha256(Path(__file__).parent/name)!=value:
            raise ValueError('Training code changed since scheduling: '+name)
    metadata=read_json_snapshot(experiments/IDS[2]/'experiment.json')
    for records in metadata['sources'].values():
        for row in records:
            for value in row.values():
                if isinstance(value,dict) and 'path' in value and 'mtime_ns' in value:
                    if file_identity(value['path'])!=value:
                        raise ValueError('Current source identity changed: '+value['path'])
    for experiment in (experiments/IDS[1]/'experiment.json',experiments/IDS[2]/'experiment.json'):
        metadata=read_json_snapshot(experiment)
        for path,value in metadata['baseline_checkpoints'].items():
            if sha256(path)!=value:
                raise ValueError('Reference checkpoint was modified')
    return dict(reports=reports,checkpoints=rows,sources=sources,read_only=True,new_inference=False,
                test_used=False,source_identities_unchanged=True)


def make_report(output,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
    from reportlab.lib.pagesizes import A4
    import pymupdf
    plt.rcParams.update({'font.size':11,'axes.titlesize':11,'axes.labelsize':11,'xtick.labelsize':11,
                         'ytick.labelsize':11,'legend.fontsize':11,'font.family':'DejaVu Sans'})
    reports=result['reports'];fig,axes=plt.subplots(2,2,figsize=(7,5.8))
    fig.subplots_adjust(left=.12,right=.98,top=.94,bottom=.23,hspace=.45,wspace=.38)
    all_f1=[h['validation']['active_f1'] for r in reports for m in r['report']['reports'] for h in m['history']]
    for i,(ax,name) in enumerate(zip(axes.flat,NAMES)):
        for r,color in zip(reports,('#256b9b','#008477','#a64f7b')):
            row=r['report']['reports'][i]
            ax.plot(range(1,6),[h['validation']['active_f1'] for h in row['history']],'-o',
                    markersize=3,label=r['label'],color=color)
        ax.set(title=name,xlabel='Эпоха',ylabel='Val active F1',xticks=range(1,6),ylim=(min(all_f1)-.004,max(all_f1)+.004))
        ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=1,frameon=False)
    chart=output/'validation_curves.png';fig.savefig(chart,dpi=170);plt.close(fig)
    pdfmetrics.registerFont(TTFont('BriefArial','C:/Windows/Fonts/arial.ttf'))
    pdfmetrics.registerFont(TTFont('BriefBold','C:/Windows/Fonts/arialbd.ttf'))
    body=ParagraphStyle('body',fontName='BriefArial',fontSize=11,leading=14,spaceAfter=8)
    title=ParagraphStyle('title',parent=body,fontName='BriefBold',fontSize=16,leading=20,spaceAfter=12)
    heading=ParagraphStyle('head',parent=body,fontName='BriefBold',fontSize=12,leading=16)
    story=[];texts=[]
    def para(text,style=body):
        texts.append(text);story.append(Paragraph(text,style))
    para('SynthTab Dev: краткие результаты',title)
    para('Для Лизы и Вали · 15 октября 2026 · полный Dev Val, не Test')
    para('Все три опыта завершены: четыре модели × пять эпох. Train: 1 572 472 кадра; Val: 200 261. Adam, batch 256, FP32, CUDA, seed 42, context 1, вес тишины 0,1. Между опытами новые веса; LR- и WD-опыты имеют проверенные одинаковые начальные веса. WD — обычный weight decay в Adam, не AdamW.')
    para('Val active F1: best / последняя эпоха',heading)
    table=[['Модель','LR=0.001','LR=0.0003','LR=0.0003\nWD=0.0001']]
    for i,name in enumerate(NAMES):
        table.append([name]+[f"{r['report']['reports'][i]['best']['active_f1']:.4f} / {r['report']['reports'][i]['last']['active_f1']:.4f}" for r in reports])
    t=Table(table,colWidths=[132,124,124,124],repeatRows=1)
    t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'BriefArial'),('FONTSIZE',(0,0),(-1,-1),11),
                          ('FONTNAME',(0,0),(-1,0),'BriefBold'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eeec')),
                          ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
                          ('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#c8d3d0'))]))
    story.extend([t,Spacer(1,12)])
    para('Что получилось',heading)
    para('• Меньший LR улучшил best и last у трёх моделей из четырёх; baseline стал хуже исходного опыта.<br/>• Лучший наблюдаемый Val F1: <b>0,4171</b> у Truncated U-Net при LR=0.0003 без WD, на первой эпохе.<br/>• WD улучшил best у baseline, Full и Additive. У Truncated best слегка снизился (0,4171 → 0,4147), но last вырос (0,3947 → 0,3997). Универсального улучшения нет.')
    para('В 9 из 12 запусков лучший Val F1 получен на первой эпохе. Это повод исследовать обобщение и критерий остановки, а не автоматически добавлять десятки эпох. Один seed не позволяет утверждать статистически устойчивое превосходство.')
    para('Проверки и состояние',heading)
    para('Прочитаны 24 best/last checkpoint: пять эпох у всех last, по 30 715 шагов, конечные веса и состояния Adam. Пострунные метрики пересчитаны из сохранённых матриц 26×26 и совпали с отчётами; новый inference не запускался. Сигнатуры данных и контрольные суммы reference-checkpoint совпали.')
    para('Windows перезапустилась для обновления утром; LR-опыт восстановлен, завершённые модели не обучались заново. LR-очередь завершилась в 08:21, WD — в 15:27. Сейчас новых обучений не запущено.')
    story.append(PageBreak())
    para('Как менялся Val active F1',title)
    story.append(Image(str(chart),width=504,height=504*5.8/7))
    para('Кривые содержат все пять реально сохранённых эпох. Общая шкала Y; best выбирается по Val active F1, last — пятая эпоха. Здесь сравнение по валидации, не окончательный рейтинг качества на Test.')
    para('Время и следующий шаг',heading)
    durations=[]
    for r in reports:
        minutes=[sum(x['runtime']['phases'].values())/60 for x in r['report']['reports']]
        durations.append(r['label']+': '+', '.join(f'{x:.1f}' for x in minutes)+' мин')
    para('Записанные фазы training/validation/checkpoint/export, в порядке Baseline / Full / Truncated / Additive:<br/>'+'<br/>'.join(durations)+'. Это не wall-clock: простой при перезапуске и часть инициализации не включены.')
    para('GuitarSet подготовлен отдельно: 357 записей, 3 в карантине; обучение и оценка на нём ещё не выполнялись. Спецификации 1D U-Net++/LinkNet готовы, сами модели пока не реализованы. Предлагаемый следующий шаг: согласовать внешнюю проверку переноса на GuitarSet и повтор ключевых сравнений с несколькими seed. Test остаётся закрытым; автоматически ничего не запускаем.')
    para('Источники: три оригинальных report.json, новые per_string.json и прежняя пострунная диагностика; полный индекс путей, SHA-256 и результатов проверки — audit.json рядом с PDF. Картинка: validation_curves.png. Подробные исходные отчёты опытов сохранены отдельно.')
    path=output/'Valya_Dev_Summary.pdf'
    def footer(canvas,doc):
        canvas.setFont('BriefArial',11);canvas.drawString(42,23,'GuitarTabs · Dev controls');canvas.drawRightString(A4[0]-42,23,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=35,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
    preview=output/'pdf_preview';preview.mkdir(exist_ok=True)
    with pymupdf.open(path) as doc:
        sizes=[s['size'] for page in doc for block in page.get_text('dict')['blocks'] if 'lines' in block
               for line in block['lines'] for s in line['spans']]
        if min(sizes)<10.99 or len(doc)!=2:
            raise ValueError(f'Expected two pages with >=11 pt text; got {len(doc)} pages')
        for i,page in enumerate(doc):
            page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(preview/f'page_{i+1:02d}.png')
        atomic_json_save(dict(pages=len(doc),minimum_text_pt=min(sizes),visual_review_pending=True),output/'pdf_checks.json')
    (output/'SUMMARY.md').write_text('\n\n'.join(texts),encoding='utf-8')
    atomic_json_save(dict(image=str(chart),sources=[str(Path(p)) for p in result['sources'] if p.endswith('report.json')],
                          description='Actual full-Val F1 curves, five epochs, seed42'),output/'image_index.json')
    return path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    directory=args.root/'monitors'/'report'/'dev_controls_20261015'
    directory.mkdir(parents=True,exist_ok=True)
    with Monitor(directory,'report',chunk='Итоги Dev: LR и регуляризация') as monitor, stage_logs(directory):
        torch.set_num_threads(2);require_space(args.root,reserve_gib=100)
        result=audit(args.root,monitor);atomic_json_save(result,args.output/'audit.json')
        monitor.update(phase='Export compact PDF and actual curves')
        path=make_report(args.output,result)
        atomic_json_save(dict(complete=True,pdf=str(path),checkpoints=24,new_training=False,test_used=False),args.output/'result.json')
        monitor.update(completed=24,total=24,last_success=str(path))


if __name__=='__main__':
    main()
