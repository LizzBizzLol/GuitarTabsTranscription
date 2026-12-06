"""Actual short-pilot measurements; no fabricated epochs or feature semantics."""
import json
from pathlib import Path

import torch
from audio_utils import atomic_json_save
from next_stage_report import pdf_report


def export_report(folder, report, prior):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(folder)
    batch = report['batch_size']
    plt.rcParams.update({'font.size':11, 'axes.titlesize':11, 'axes.labelsize':11,
                         'xtick.labelsize':11, 'ytick.labelsize':11, 'legend.fontsize':11})
    rows = report['reports']
    summary = [
        'Две 1D-адаптации по закреплённым спецификациям, не точные реплики исходных 2D-моделей.',
        f'Короткий Dev-пилот: 32768 Train и 8192 Val кадров; один проход, seed42, Adam LR=0.0003, WD=0, FP32, batch{batch}, context1. Строгая детерминированность.',
        'Свежие веса. Проверены остановка после первого сохранённого шага, resume и восстановление завершённого бюджета. Пилотные веса не переносить в основной опыт.',
        'SynthTab Test и GuitarSet не использованы. Основное обучение не запускалось. Один короткий проход не задаёт окончательный рейтинг моделей.']
    for r in rows:
        rt, p = r['runtime'], r['runtime']['phases']
        summary += [f"{r['model']}: {r['parameters']:,} параметров; Train loss={r['history'][0]['train_loss']:.4f}; Val loss={r['validation']['loss']:.4f}; active F1={r['validation']['active_f1']:.4f}.",
                    f"Init {rt['initialization_seconds']:.2f} с; Train {p['training']:.2f} с; Val {p['validation']:.2f} с; checkpoint {p.get('checkpoint',0):.2f} с; экспорт {p.get('export',0):.2f} с. Скорость {r['frames_per_second']:.1f} кадров/с. RAM {rt['peak_ram_bytes']/2**30:.2f} ГиБ; Torch VRAM {rt['peak_gpu_bytes']/2**20:.0f} МиБ."]
    fig, axes = plt.subplots(2, 1, figsize=(7, 4), layout='constrained')
    for ax, r in zip(axes, rows):
        path = folder/f'batch_{batch}'/r['model']/'step_loss.jsonl'
        measured = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        ax.plot([m['step'] for m in measured], [m['loss'] for m in measured], linewidth=.8)
        ax.set(title=r['model']+' | short Dev pilot', xlabel='Optimizer step', ylabel='Batch loss')
    chart = folder/'step_loss_comparison.png'
    fig.savefig(chart, dpi=160); plt.close(fig)
    sections = [dict(title='U-Net++ и LinkNet: Dev-пилоты', text=summary, images=[])]
    forecast = [
        f"Датасеты и сверка: {report['initialization_seconds']:.2f} с. Охват групп Train/Val: {report['group_coverage']['train']}/{report['group_coverage']['val']}.",
        'Ниже предварительная экстраполяция пяти эпох на полный Dev. Train и Val указаны отдельно; checkpoint, инициализация и экспорт не включены. Маленькая выборка и резидентность кэша отличаются; срок не гарантирован.']
    for r in rows:
        forecast.append(f"{r['model']}: Train {r['estimated_train_5_epochs_seconds']/3600:.2f} ч; Val {r['estimated_val_5_epochs_seconds']/3600:.2f} ч.")
    forecast += [f"Прежний пилот {prior['attempt']}: те же индексы кадров, но LR=0.001 вместо 0.0003; прямой рейтинг F1 некорректен. Четыре прежние модели, batch{prior['batch_size']}.",
                 'Источники чисел: report.json; batch_*/<модель>/result.json, runtime.json, step_loss.jsonl и artifacts/curves.json. Отсутствующие точки не восстановлены.']
    sections.append(dict(title='Скорость и реальные шаговые loss', text=forecast, images=[str(chart)]))
    for r in rows:
        root = folder/f'batch_{batch}'/r['model']/'artifacts'
        for epoch in (0, 1):
            payload = torch.load(root/f'maps_epoch_{epoch:03d}_sample_00.pt', map_location='cpu', weights_only=True)
            fig, axes = plt.subplots(2, 1, figsize=(7, 4.3), layout='constrained')
            for ax, (layer, tensor) in zip(axes, payload['maps'].items()):
                im = ax.imshow(tensor[0].numpy(), aspect='auto', origin='lower', interpolation='nearest')
                ax.set(title=f'{layer} | epoch {epoch}', xlabel='Frequency position (not exact Hz)', ylabel='Channel')
                fig.colorbar(im, ax=ax, label='Activation')
            chart = folder/f"{r['model']}_features_epoch_{epoch}.png"
            fig.savefig(chart, dpi=160); plt.close(fig)
            sections.append(dict(title=r['model']+f': активации, эпоха {epoch}', text=[
                'Один и тот же закреплённый звучащий Val-пример для обеих моделей. Первый и глубокий уровни; отдельные шкалы.',
                f"Кадр {payload['metadata']['frame']}; группа {payload['metadata']['group_id']}.",
                'Это активации модели, не доказанные детекторы тоник или обертонов. Остальные закреплённые примеры сохранены в artifacts.',
                f'Источник: batch_{batch}/'+r['model']+f'/artifacts/maps_epoch_{epoch:03d}_sample_00.pt'], images=[str(chart)]))
    pdf_report(folder, 'Short architecture pilots', sections)
    text = '# Короткие Dev-пилоты U-Net++ и LinkNet\n\n'+'\n\n'.join(summary+forecast)+'\n'
    (folder/'REPORT.md').write_text(text, encoding='utf-8')
    atomic_json_save(dict(report='report.json', identity='identity.json', selection='selection.json',
                         figures=[dict(path=p, source=s.get('text',[])[-1]) for s in sections for p in s.get('images',[])],
                         feature_maps='batch_*/model/artifacts/maps_epoch_*.pt',
                         limitation='Short diagnostic pilot, not main training or proven note detectors'), folder/'artifact_index.json')
