"""Render saved diagnostics and pilot histories; never run new training or Test."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

import models
from audio_utils import atomic_json_save, file_identity
from dataset import cached_features
from experiment_runner import MODEL_ORDER, load_config, stage_logs
from process_monitor import Monitor
from training_artifacts import plot_history
from visualizer import extract_feature_maps, plot_feature_maps


def generate(config,monitor):
    root=Path(config['root'])
    benchmark=json.loads((root/'benchmark_result.json').read_text(encoding='utf-8'))
    profile=json.loads((root/'profile_result.json').read_text(encoding='utf-8'))
    pilot=json.loads((root/'pilot_result.json').read_text(encoding='utf-8'))
    if not benchmark.get('complete') or not profile.get('complete'):
        raise ValueError('Completed diagnostic reports required')
    output=root/'reports'/f"diagnostics_{benchmark['run_key'][:12]}"
    output.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    sources=[root/'benchmark_result.json',root/'profile_result.json',root/'pilot_result.json']
    monitor.update(total=8,unit='stages',completed=0)
    def save(fig,name,description):
        if monitor.stopping():
            raise InterruptedError('Stop requested')
        fig.savefig(output/name,dpi=160)
        plt.close(fig)
        artifacts.append(dict(path=name,description=description))
        monitor.update(current_file=name,last_success=name)
    totals={k:sum(row['seconds'] for row in rows) for k,rows in benchmark['loaders'].items()}
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    bars=ax.bar(list(totals),list(totals.values()),color=['#78848a','#a18c62','#3879a5','#6c688d','#168777'])
    ax.bar_label(bars,fmt='%.1f s',padding=3)
    ax.set(title='Same 16,384 measured frames per model | four models total',ylabel='Measured pass time (seconds)')
    ax.set_ylim(0,max(totals.values())*1.16)
    save(fig,'loaders.png','Пять загрузчиков: одинаковые примеры, batch 256, FP32; без времени подготовки и инициализации.')
    monitor.update(completed=1)
    rows=benchmark['numerical']
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,name in zip(axes.flat,MODEL_ORDER):
        for amp,color,label in [(False,'#3879a5','FP32'),(True,'#168777','AMP FP16')]:
            points=sorted((r['batch_size'],r['frames_per_second']) for r in rows if r['model']==name and r['amp']==amp and r['state']=='completed')
            if points:
                ax.plot(*zip(*points),'o-',label=label,color=color)
        ax.set(title=name,xlabel='Batch size',ylabel='Frames / second',xticks=[256,512,1024])
        ax.legend()
    save(fig,'batch_amp_speed.png','Скорость режимов. Размер батча и AMP меняют математический режим; это не рейтинг качества.')
    monitor.update(completed=2)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    chosen=benchmark['loaders'][benchmark['selected_loader']]
    for group,label,color in [(benchmark['loaders']['validated'],'validated','#3879a5'),(chosen,benchmark['selected_loader'],'#168777')]:
        x=[f"{r['model']}\n{label}" for r in group]
        ax.bar(x,[r['data_seconds'] for r in group],label=f'{label}: data',color=color)
        ax.bar(x,[r['compute_seconds'] for r in group],bottom=[r['data_seconds'] for r in group],label=f'{label}: GPU',color='#e4ac52')
    ax.set(ylabel='Seconds',title='Measured loading and compute time (synchronized GPU)')
    ax.tick_params(axis='x',labelrotation=35,labelsize=7)
    ax.legend(fontsize=8,ncol=2)
    save(fig,'loading_compute.png','Время получения батчей и вычислений в полном измеряемом проходе.')
    monitor.update(completed=3)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,row in zip(axes.flat,chosen):
        ax.plot(range(1,len(row['losses'])+1),row['losses'],color='#3879a5')
        ax.set(title=row['model'],xlabel='Measured step (after warmup)',ylabel='Train batch loss')
    fig.suptitle('Short benchmark training | not full learning curves')
    save(fig,'diagnostic_step_loss.png','Реальные loss каждого измеренного шага packed/FP32/batch256, после прогрева.')
    monitor.update(completed=4)
    manifest=json.loads(Path(config['chunks'][0]['manifest']).read_text(encoding='utf-8'))
    sample=None
    for record in manifest['records']:
        if record['split']!='val':
            continue
        payload=torch.load(record['labels_path'],mmap=True,weights_only=True)
        active=(payload['labels']!=25).any(dim=1).nonzero()
        if len(active):
            frame=int(active[0])
            features=cached_features(record['audio_path'],manifest['cache_dir'])
            sample=(features[frame:frame+1].clone(),dict(record,frame=frame))
            break
    notes=[]
    attempt=str(pilot.get('attempt',''))
    # Pilot_result has an attempt in current versions; older reports use the
    # matching pilot_results filename. Never choose arbitrary newest weights.
    if not attempt:
        for path in (root/'pilot_results').glob('*.json'):
            if json.loads(path.read_text(encoding='utf-8'))==pilot:
                attempt=path.stem
                break
    pilot_histories={}
    for name in MODEL_ORDER:
        paths=list((root/'pilot'/name/config['chunks'][0]['id']).glob(f'batch_{pilot["batch_size"]}_trial_{attempt}/last_checkpoint.pt')) if attempt else []
        if len(paths)!=1:
            notes.append(f'{name}: совместимые веса нужной попытки не найдены; карты не созданы.')
            continue
        checkpoint=torch.load(paths[0],map_location='cpu',weights_only=True)
        sources.append(paths[0])
        history=checkpoint['history']
        pilot_histories[name]=history
        fig=plot_history(history,f'{name} | short pilot: {len(history)} epoch(s)')
        save(fig,f'pilot_{name}.png','Короткий пилот; одна эпоха является одной точкой, отсутствующие точки не выдуманы.')
        model=getattr(models,name)()
        try:
            model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        except RuntimeError as exc:
            notes.append(f'{name}: несовместимые веса; {exc}')
            continue
        if sample:
            maps=extract_feature_maps(model,sample[0].unsqueeze(0))
            fig,_=plot_feature_maps(maps)
            fig.suptitle(f'{name} | short pilot epoch {len(history)} | fixed sounding Val frame\nActivations, not proven tonic/overtone detectors')
            save(fig,f'pilot_features_{name}.png','Один и тот же звучащий Val-кадр; веса короткого пилота. Карты не доказывают распознавание тоник/обертонов.')
    atomic_json_save(dict(histories=pilot_histories,example=sample[1] if sample else None,notes=notes),output/'pilot_evidence.json')
    monitor.update(completed=6)
    table='\n'.join(f'| {name} | {value:.2f} |' for name,value in totals.items())
    numerical='\n'.join(f"| {r['model']} | {r['batch_size']} | {'AMP FP16' if r['amp'] else 'FP32'} | {r.get('frames_per_second',0):.1f} | {r['state']} |" for r in rows)
    pilot_table='\n'.join(f"| {r['model']} | {r['seconds']:.2f} | {r['validation']['active_f1']:.4f} |" for r in pilot['reports'])
    recommendation='\n'.join(f"- {name}: batch {r['batch_size']}, {'AMP FP16' if r['amp'] else 'FP32'}, {r['frames_per_second']:.1f} кадров/с; пик VRAM {r['peak_gpu_bytes']/2**20:.0f} МиБ; минимально свободно {r['min_gpu_free_bytes']/2**20:.0f} МиБ; пропущено AMP-шагов {r['skipped_amp_steps']}." for name,r in benchmark['recommendations'].items())
    # Keep all source numbers, not approximated chart values, in the artifact index.
    atomic_json_save(dict(benchmark=benchmark,profile=profile,pilot=pilot),output/'source_results.json')
    text=f'''# Проверки GuitarTabs: отчёт для лабораторной

## Что мы проверяли
Основное обучение не запускалось. Пилоты проверяли обучение и восстановление,
диагностика — скорость. Нельзя считать эти результаты окончательным рейтингом моделей.
Инфраструктурные тесты проверяют формы, JAMS/темп/границы нот, group splits,
loss, backward, точный resume, повреждения и атомарную запись. Их успешность
не является измерением качества транскрипции.

## Пилот четырёх моделей
Один короткий проход: до 16 Train-групп/32768 кадров, 8 Val-групп/8192 кадров;
Test не использован. Batch 256, FP32, Adam 0.001, seed 42, silence weight 0.1.
Реальные метрики относятся только к этому Val, а не к полному датасету.

| Модель | Время, с | Val active F1 |
|---|---:|---:|
{pilot_table}

Восстановление пилота проверено на прерванном сохранённом шаге.
Предыдущая проверка оптимизации подтвердила одинаковые веса, BN buffers,
optimizer state и историю относительно прежнего пилота.

## Почему обучение казалось медленным
В малом рабочем наборе 64 батча baseline заняли 132.685 с,
LRU64 — 28.637 с, LRU64 с переиспользованием проверок — 24.065 с.
Это преимущество малого набора, помещающегося в кэш: полный Train существенно больше.
Два процесса в прежнем ограниченном опыте сократили общее время
с 187.195 до 105.639 с (43.6%); обычная очередь осталась последовательной.
Результат нельзя переносить автоматически на Dev или полный проход.

## Финальная матрица загрузчиков
Полный пул Train Les Paul: 3605 треков; измеряется фиксированная выборка кадров,
не весь пул. 4096 кадров прогрева и 16384 измеряемых на модель; Val 8192 кадров.
Один процесс за раз, batch 256, FP32, одинаковые начальные веса и порядок кадров.
Test не использован. Проверка эквивалентности загрузчиков включала итоговые
веса/BN/optimizer и примеры. Строгая детерминированность не отключалась.

| Загрузчик | Сумма измеряемых проходов 4 моделей, с |
|---|---:|
{table}

Выбран {benchmark['selected_loader']}: ускорение против validated
{totals['validated']/totals[benchmark['selected_loader']]:.2f} раза.
Время упаковки (отдельная цена подготовки): {benchmark['packing']['preparation_seconds']:.2f} с.
Инициализация и проверка packed также оплачиваются отдельно при запуске процесса.
Они не включены в столбец выше. Исходный кэш сохранён.

![Загрузчики](loaders.png)
![Чтение и вычисления](loading_compute.png)

## Batch size и AMP
Каждый режим обрабатывал одинаковое число кадров, но изменение batch size
меняет количество шагов и оптимизацию. AMP меняет численную точность.
Короткий Val не доказывает сохранение качества, настройки не применены автоматически.

| Модель | Batch | Режим | Кадров/с | Состояние |
|---|---:|---|---:|---|
{numerical}

Самые быстрые допустимые варианты по сохранённому отчёту:
{recommendation}

![Скорость режимов](batch_amp_speed.png)
![Loss диагностических шагов](diagnostic_step_loss.png)

## Как показать обучение и признаки
В pilot_*.png показаны сохранённые эпохи пилота. Если эпоха одна, есть одна
точка, а не достроенная кривая. В pilot_features_*.png — первый и глубокий
слои на одном звучащем Val-кадре. Карты показывают активации, не доказанные
детекторы тоник и обертонов. Пример и источники весов записаны в индекс.
Будущее обучение будет сохранять Train/Val loss и active F1 после эпох,
а для Dev — карты на фиксированных Val-примерах до обучения и после эпох.

## Ограничения
Полный срок обучения пока не обещаем: кэш, валидация, checkpoint и температура
GPU влияют на него. Старые прогнозы 70 и 28.5 суток не являются обязательством.
SynthTab имеет известные ошибки синтеза повторных нот и лицензию CC BY-NC 4.0.
Официальный источник: https://github.com/yongyizang/SynthTab.
Баланс Dev будет измерен отдельно, не предполагается по размеру архива.
Отсутствующие карты/ограничения: {notes or 'нет'}.
'''
    (output/'REPORT.md').write_text(text,encoding='utf-8')
    index=dict(artifacts=artifacts,sources=[file_identity(path) for path in sources],
               example=sample[1] if sample else None,notes=notes,report='REPORT.md')
    atomic_json_save(index,output/'index.json')
    (output/'INDEX.md').write_text('# Артефакты лабораторной\n\n'+ '\n'.join(f"- [{a['path']}]({a['path']}): {a['description']}" for a in artifacts),encoding='utf-8')
    monitor.update(completed=8,last_success=str(output/'REPORT.md'))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='training_config.json')
    args=parser.parse_args()
    config=load_config(args.config)
    directory=Path(config['root'])/'monitors'/'report'/'diagnostics'
    directory.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    with stage_logs(directory),Monitor(directory,'report',chunk='Вчерашние замеры') as monitor:
        print(generate(config,monitor))
