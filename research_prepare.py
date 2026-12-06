"""Monitored, CPU-only research documents; never trains or evaluates models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

from audio_utils import atomic_json_save, file_identity
from process_monitor import Monitor, read_json_snapshot, require_space

TASKS = ('guitarset_protocol', 'architecture_specs', 'lab_catalog')
MODEL_ORDER = ('TabCNNBaseline', 'FullFrequencyUNet', 'TruncatedFrequencyUNet', 'AdditiveFrequencyEncoder')
REPO = Path(__file__).resolve().parent


def digest(path, progress=None):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            result.update(block)
            if progress:
                progress(len(block))
    return result.hexdigest()


def check_stop(monitor):
    if monitor.stopping():
        raise InterruptedError('Research preparation stopped')
    if getattr(monitor, 'resource_error', None):
        raise monitor.resource_error
    monitor.update()


@contextmanager
def resource_guard(monitor, reserve=100):
    """Set the Windows hard per-process limit as well as portable sampled guards."""
    from guitarset_workflow import cpu_memory
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    handle = None
    if os.name == 'nt':
        import ctypes
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                        ('flags', ctypes.c_uint32), ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t),
                        ('active', ctypes.c_uint32), ('affinity', ctypes.c_size_t),
                        ('priority', ctypes.c_uint32), ('scheduling', ctypes.c_uint32)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_limit', ctypes.c_size_t),
                        ('job_limit', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel.CreateJobObjectW(None, None)
        limits = Extended(); limits.basic.flags = 0x100; limits.process_limit = 2 * 2**30
        if not handle or not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
            kernel.CloseHandle(handle)
            raise ctypes.WinError(ctypes.get_last_error())
    quit_event = threading.Event()
    def sample():
        try:
            while not quit_event.is_set():
                ram = cpu_memory()
                if ram > 2 * 2**30:
                    raise MemoryError('Research worker exceeds 2 GiB RAM')
                require_space(monitor.directory, reserve_gib=reserve)
                monitor.update(ram_bytes=ram, gpu_bytes=0, cpu_threads=2, ram_limit_bytes=2*2**30)
                quit_event.wait(1)
        except BaseException as error:
            monitor.resource_error = error
    thread = threading.Thread(target=sample, daemon=True); thread.start()
    try:
        yield
        check_stop(monitor)
    finally:
        quit_event.set(); thread.join()
        if handle:
            kernel.CloseHandle(handle)


def write_markdown(folder, title, paragraphs, sources=()):
    text = '# ' + title + '\n\n' + '\n\n'.join(paragraphs)
    if sources:
        text += '\n\n## Источники\n\n' + '\n'.join('- '+str(x) for x in sources)
    path = Path(folder) / 'REPORT.md'
    path.write_text(text + '\n', encoding='utf-8')
    if path.read_text(encoding='utf-8') != text + '\n':
        raise OSError('UTF-8 report verification failed')


def protocol_summary(manifest):
    records = manifest['records']
    performers = Counter(row['performer_id'] for row in records)
    if set(performers) != {f'{i:02d}' for i in range(6)}:
        raise ValueError('Expected six GuitarSet performers')
    for row in records:
        stem = Path(row['annotation_path']).stem
        if not re.fullmatch(r'0[0-5]_.+_(comp|solo)', stem):
            raise ValueError('Unknown GuitarSet recording identifier: '+stem)
        if stem[:2] != row['performer_id'] or stem[3:].rsplit('_', 1)[0] != row['composition_id']:
            raise ValueError('Performer/composition identifier mismatch')
    compositions = defaultdict(set)
    for row in records:
        compositions[row['composition_id']].add(row['performer_id'])
    return dict(accepted=len(records), rejected=len(manifest['rejected']), frames=manifest['total_frames'],
                performers=dict(sorted(performers.items())), compositions=len(compositions),
                compositions_shared_across_performers=sum(len(v)>1 for v in compositions.values()),
                styles=dict(Counter(row['performance_style'] for row in records)),
                duration_seconds=sum(row['duration_seconds'] for row in records),
                precision_records=sum(bool(row['timestamp_precision_events']) for row in records),
                quarantine=manifest['rejected'], splits_assigned=False, evaluated=False, trained=False)


def guitarset_protocol(config, folder, monitor):
    source = Path(config['root'])/'guitarset'/'prepared_precision_v2'/'manifest.json'
    manifest = read_json_snapshot(source)
    if not manifest['complete'] or manifest['splits_assigned']:
        raise ValueError('Completed unsplit GuitarSet preparation required')
    report = protocol_summary(manifest)
    if report['accepted']!=357 or report['rejected']!=3:
        raise ValueError('Expected the approved 357-record GuitarSet subset and three quarantined records')
    candidates = []
    for row in manifest['records']:
        for kind in ('audio', 'annotation'):
            path = Path(row[kind+'_path'])
            if file_identity(path) != row['signature'][kind]:
                raise ValueError('GuitarSet source changed: '+str(path))
            candidates.append((kind, path, None))
        for kind in ('features', 'labels'):
            candidates.append((kind, Path(row[kind]['path']), row[kind]['sha256']))
    for row in manifest['rejected']:
        for kind in ('audio','annotation'):
            path=Path(row[kind+'_path'])
            if file_identity(path)!=row['signature'][kind]:
                raise ValueError('Quarantined GuitarSet source changed')
            candidates.append((kind,path,None))
    total = sum(p.stat().st_size for _,p,_ in candidates)
    monitor.update(total=total, unit='bytes', phase='Read-only hashes and exact duplicate scan')
    done = 0; duplicates = defaultdict(list)
    def advance(n):
        nonlocal done
        done += n; check_stop(monitor); monitor.update(completed=done)
    for kind,path,expected in candidates:
        check_stop(monitor); monitor.update(current_file=str(path))
        before = file_identity(path); value = digest(path, advance)
        if file_identity(path) != before or (expected and expected != value):
            raise ValueError('Prepared GuitarSet content changed: '+str(path))
        if kind in ('audio', 'annotation'):
            duplicates[(kind,value)].append(str(path))
    report['exact_file_duplicates'] = [dict(kind=k[0],sha256=k[1],paths=v)
                                       for k,v in duplicates.items() if len(v)>1]
    # WAV headers and JAMS metadata can differ; also compare decoded PCM and canonical notes.
    import soundfile as sf
    semantic = defaultdict(list)
    for row in manifest['records']:
        check_stop(monitor)
        path = Path(row['audio_path']); before = file_identity(path)
        pcm = hashlib.sha256()
        with sf.SoundFile(path) as stream:
            pcm.update(json.dumps([stream.samplerate,stream.channels,stream.frames]).encode())
            for block in stream.blocks(blocksize=65536, dtype='float64', always_2d=True):
                check_stop(monitor); pcm.update(block.tobytes())
        if file_identity(path) != before:
            raise ValueError('WAV changed during duplicate check')
        semantic[('decoded_audio',pcm.hexdigest())].append(str(path))
        jam = read_json_snapshot(row['annotation_path'])
        notes = sorted((str(a['annotation_metadata']['data_source']), n['time'], n['duration'], n['value'])
                       for a in jam['annotations'] if a['namespace']=='note_midi' for n in a['data'])
        semantic[('note_midi',hashlib.sha256(json.dumps(notes,sort_keys=True).encode()).hexdigest())].append(row['annotation_path'])
    report['semantic_exact_duplicates'] = [dict(kind=k[0],sha256=k[1],paths=v) for k,v in semantic.items() if len(v)>1]
    monitor.update(phase='Verified identifiers and content; writing proposed protocols')
    paragraphs = [
        f"Проверено {report['accepted']} записей, {report['frames']} кадров; карантин: {report['rejected']}. Идентификаторы шести исполнителей и композиций проверены по именам JAMS.",
        'Протокол A (предлагается первым): внешняя оценка замороженных SynthTab Dev-моделей на всех допустимых GuitarSet-записях. Не обучать и не подбирать параметры на GuitarSet. Checkpoint выбирать заранее по Dev Val, единый best-критерий для всех моделей. Вычислять общие и пострунные метрики, отдельно по исполнителям, comp/solo; доверительные интервалы будущего отчета строить по целым записям, не кадрам.',
        'Результат A измеряет перенос с синтетики на реальные записи. Аудио SynthTab и GuitarSet разное, но отсутствие всех совпадающих музыкальных произведений не доказано: нужен отдельный аудит композиционных названий до оценки. GuitarSet не заменяет закрытый SynthTab Dev Test.',
        'Протокол B (будущий отдельный эксперимент): шесть внешних folds, в каждом один исполнитель целиком Test; следующий исполнитель по циклу 00..05 целиком Val, четыре остальных Train. Все фрагменты одной записи остаются вместе. Вложенные настройки выбирать только по Val. Сейчас folds описаны, но файлы split не создаются и данные не загружаются в обучение.',
        f"В {report['compositions_shared_across_performers']} композициях участвует более одного исполнителя. Поэтому B проверяет нового исполнителя, а не обязательно новую композицию; запрещено называть его composition-disjoint. Для проверки новых произведений нужен другой согласованный протокол. Идентификатор композиции отражает имя задания GuitarSet, а не доказанное тождество произведений между разными корпусами.",
        'Точные дубли аудио проверены по файлам и декодированным PCM; аннотации по файлам и каноническим note_midi без служебных метаданных. Обнаруженные группы сохраняются в JSON для будущего группирования, а не удаляются автоматически.',
        'Две известные сдвинутые записи и один конфликт остаются в карантине. Разрешенная численная погрешность не больше половины исходного сэмпла принята только без изменения границы кадров; JAMS и времена не исправлены. Лицензия GuitarSet CC BY 4.0; SynthTab CC BY-NC 4.0 требует отдельного соблюдения условий использования моделей/данных.'
    ]
    atomic_json_save(report, folder/'result.json')
    write_markdown(folder,'GuitarSet: предлагаемые протоколы, не оценка',paragraphs,[str(source),'https://github.com/marl/GuitarSet'])
    return dict(title='GuitarSet: протоколы',text=paragraphs,images=[],source=str(folder/'result.json'))


def conv_count(a,b,k=3,bias=True,bn=True):
    return a*b*k + (b if bias else 0) + (2*b if bn else 0)


def architecture_spec():
    channels = (32,64,128,256)
    head = 6*(32*256*26+26)
    nodes = []; encoder = 0; decoder = 0
    for i,c in enumerate(channels):
        a = 1 if i==0 else channels[i-1]
        p = conv_count(a,c)+conv_count(c,c); encoder += p
        nodes.append(dict(name=f'X{i}_0',channels=c,frequency=256//2**i,parameters=p))
    for j in range(1,4):
        for i in range(4-j):
            c = channels[i]; up = conv_count(channels[i+1],c,2,bn=False)
            p = conv_count((j+1)*c,c)+conv_count(c,c)+up; decoder += p
            nodes.append(dict(name=f'X{i}_{j}',channels=c,frequency=256//2**i,parameters=p,
                              inputs=[f'X{i}_{k}' for k in range(j)]+[f'up(X{i+1}_{j-1})']))
    unet = dict(name='NestedFrequencyUNet1D', channels=channels, nodes=nodes,
                encoder_parameters=encoder,decoder_parameters=decoder,head_parameters=head,
                parameters=encoder+decoder+head,head_features=8192)
    # Two residual units per level; the first changes channels and downsamples.
    link_encoder = conv_count(1,32,bias=False)
    link_nodes = [dict(name='stem',channels=32,frequency=256)]
    for i,(a,c) in enumerate(zip((32,64,128),(64,128,256))):
        p = conv_count(a,c,bias=False)+3*conv_count(c,c,bias=False)+conv_count(a,c,1,bias=False)
        link_encoder += p; link_nodes.append(dict(name=f'encoder.{i}',channels=c,frequency=128//2**i,parameters=p))
    link_decoder = 0
    for i,(a,c) in enumerate(((256,128),(128,64),(64,32))):
        reduced = a//4
        p = conv_count(a,reduced,1,bias=False)+conv_count(reduced,reduced,3,bias=False)+conv_count(reduced,c,1,bias=False)
        link_decoder += p; link_nodes.append(dict(name=f'decoder.{i}',channels=c,frequency=64*2**i,parameters=p))
    link = dict(name='LinkFrequencyUNet1D',nodes=link_nodes,encoder_parameters=link_encoder,
                decoder_parameters=link_decoder,head_parameters=head,parameters=link_encoder+link_decoder+head,
                head_features=8192)
    return dict(unetpp=unet,linknet=link,implemented=False,input=[None,1,256],output=[None,6,26])


def source_snapshot(folder):
    import truststore
    tls = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    sources = read_json_snapshot(REPO/'research_sources.json')['sources']
    cache = folder/'sources'; cache.mkdir(exist_ok=True)
    for item in sources:
        if 'repo' in item:
            request = Request(f"https://api.github.com/repos/{item['repo']}/commits/HEAD",headers={'User-Agent':'GuitarTabs-research'})
            with urlopen(request,timeout=30,context=tls) as response:
                commit = json.load(response)['sha']
            item['commit'] = commit
            item['url'] = f"https://raw.githubusercontent.com/{item['repo']}/{commit}/{item['file']}"
        request = Request(item['url'],headers={'User-Agent':'GuitarTabs-research'})
        with urlopen(request,timeout=30,context=tls) as response:
            data = response.read(4*1024*1024+1)
        if len(data)>4*1024*1024:
            raise ValueError('Source snapshot unexpectedly large')
        path = cache/(item['id']+('.pdf' if data.startswith(b'%PDF') else '.txt')); path.write_bytes(data)
        item.update(snapshot=str(path),sha256=hashlib.sha256(data).hexdigest())
    atomic_json_save(sources,folder/'sources.json')
    return sources


def architecture_diagrams(folder, spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans'})
    fig,ax = plt.subplots(figsize=(7,5),layout='constrained'); ax.axis('off')
    positions={n['name']:(int(n['name'].split('_')[1])*1.65,3-int(n['name'][1])) for n in spec['unetpp']['nodes']}
    for node in spec['unetpp']['nodes']:
        x,y=positions[node['name']]
        i,j=map(int,node['name'][1:].split('_'))
        inputs=[f'X{i-1}_0'] if j==0 and i else []
        if j:
            inputs=[f'X{i}_{k}' for k in range(j)]+[f'X{i+1}_{j-1}']
        for src in inputs:
            sx,sy=positions[src]
            curve=.18 if sy==y and x-sx>1.7 else 0
            ax.annotate('',xy=(x,y),xytext=(sx,sy),zorder=1,
                        arrowprops={'arrowstyle':'->','color':'#63847c','alpha':.8,
                                    'shrinkA':24,'shrinkB':24,'connectionstyle':f'arc3,rad={curve}'})
        ax.text(x,y,f"{node['name']}\n{node['channels']} x {node['frequency']}",ha='center',va='center',
                bbox={'boxstyle':'square,pad=.25','fc':'white','ec':'#555555'},fontsize=12,zorder=3)
    ax.set(xlim=(-.7,5.9),ylim=(-.5,3.7),title='U-Net++: 1D proposal, not trained')
    fig.savefig(folder/'unetpp_1d.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5),layout='constrained');ax.axis('off')
    left=[('stem',32,256),('E1',64,128),('E2',128,64),('E3',256,32)]
    for i,(name,c,f) in enumerate(left):
        ax.text(0,3-i,f'{name}\n{c} x {f}',ha='center',va='center',bbox={'fc':'white','ec':'#555555'},fontsize=12)
        if i:
            ax.annotate('',xy=(0,3-i+.23),xytext=(0,4-i-.23),arrowprops={'arrowstyle':'->'})
        if i<3:
            ax.text(3.7,3-i,f'D{3-i} + {name}\n{c} x {f}',ha='center',va='center',bbox={'fc':'white','ec':'#555555'},fontsize=12)
            ax.annotate('',xy=(3,3-i),xytext=(.7,3-i),arrowprops={'arrowstyle':'->','color':'#008577'})
            ax.annotate('',xy=(3.7,3-i-.23),xytext=(3.7,2-i+.23),arrowprops={'arrowstyle':'->'})
    ax.annotate('',xy=(3.7,0),xytext=(.7,0),arrowprops={'arrowstyle':'->'})
    ax.text(3.7,0,'Decoder\nstarts at E3',ha='center',va='center',fontsize=12)
    ax.set(xlim=(-.8,5),ylim=(-.5,3.7),title='LinkNet: 1D proposal, not trained')
    fig.savefig(folder/'linknet_1d.png',dpi=160);plt.close(fig)


def architecture_specs(config, folder, monitor):
    monitor.update(total=3,unit='stages',phase='Official articles and versioned code snapshots')
    sources=source_snapshot(folder);check_stop(monitor);monitor.update(completed=1)
    spec=architecture_spec();atomic_json_save(spec,folder/'result.json')
    architecture_diagrams(folder,spec);monitor.update(completed=2);check_stop(monitor)
    paragraphs=[
        'Предложения, не реализованные модели и не точное воспроизведение 2D-статей. Вход [B,1,256], выход сырых logits [B,6,26], струны 6→1. Общий контекст 1; частотные операции не смешивают время с каналами. Без softmax, дополнительных скрытых heads и предварительно обученных весов.',
        'U-Net++: уровни i=0..3 с каналами 32/64/128/256 и частотой 256/128/64/32. Каждый X(i,0): два Conv1d(k=3,p=1,bias=True)→BatchNorm1d→ReLU; перед уровнями i>0 MaxPool1d(2). Для j=1..3 и i<4-j: X(i,j)=double_block(cat[X(i,0),...,X(i,j-1),up(X(i+1,j-1))]). Каждый up отдельный ConvTranspose1d(C[i+1],C[i],k=2,stride=2,bias=True); concat только по каналам. У всех блоков BN eps=1e-5, momentum=0.1; inplace=False.',
        'Выход U-Net++ только X(0,3), Flatten 8192; шесть независимых Linear(8192,26) с bias=True. Deep supervision, dropout, pruning и промежуточные heads отсутствуют. Имена будущих hooks encoder.0..2: выходы X(0,0), X(1,0), X(2,0) до pooling; четвертый encoder.3=X(3,0). Dense-блоки отдельно nested.<i>_<j>, upsampling отдельно ups.<i>_<j>.',
        'LinkNet: stem Conv1d(1,32,k=3,p=1,bias=False)→BN→ReLU сохраняет 256. Три encoder-блока по два residual units: E1=64x128, E2=128x64, E3=256x32. Первый unit каждого уровня: Conv3 stride2→BN→ReLU→Conv3 stride1→BN; shortcut Conv1 stride2→BN; сумма→ReLU. Второй unit: две Conv3 stride1 с BN, ReLU между ними, identity shortcut, сумма→ReLU. Все Conv bias=False, BN eps=1e-5/momentum=0.1.',
        'LinkNet decoder: D(a→b)=Conv1(a,a/4)→BN→ReLU→ConvTranspose1d(a/4,a/4,k=3,stride=2,p=1,output_padding=1)→BN→ReLU→Conv1(a/4,b)→BN→ReLU; bias=False. Последовательно ReLU(D(256→128)(E3)+E2), ReLU(D(128→64)(...)+E1), ReLU(D(64→32)(...)+stem). Финал 32x256, Flatten8192, шесть Linear(8192,26,bias=True). Нет concat, pooling после decoder, pretrained ResNet или segmenting pixel-head.',
        'LinkNet hooks encoder.0 и encoder.2 снимают E1 и E3 после residual ReLU. Полноценный decoder отличает его от нашего AdditiveFrequencyEncoder. Проверять n_mels положительное кратное 8, непустой floating вход [B,1,n_mels], конечность; размер Linear=32*n_mels. Такие же проверки для U-Net++.',
        f"Аналитический расчет trainable parameters (включая bias и BN gamma/beta, без BN running buffers): U-Net++ {spec['unetpp']['parameters']:,}; LinkNet {spec['linknet']['parameters']:,}. Каждая голова имеет 8192*26+26 параметров; вместе {spec['unetpp']['head_parameters']:,}. Полная разбивка узлов находится в result.json.",
        'Будущее честное сравнение: одни Dev Train/Val, seed42, новые веса, единый выбранный LR и бюджет, batch256 FP32, context1, тот же GuitarTabLoss и sampler. Сопоставимость данных не означает равенство емкости; число параметров показывать явно. Сейчас никакие веса не создаются и forward/backward моделей не запускается.',
        'До реализации нужны CPU shape/backward/state_dict/hook tests, проверка строгой CUDA-детерминированности и resume; интеграция с loss/runner без изменения старых архитектур. Источники сохранены с SHA-256 и commit официального кода; скачанные файлы не исполняются.'
    ]
    write_markdown(folder,'Спецификации 1D U-Net++ и LinkNet',paragraphs,[s['url'] for s in sources]);monitor.update(completed=3)
    return dict(title='1D U-Net++ и LinkNet',text=paragraphs,images=[str(folder/'unetpp_1d.png'),str(folder/'linknet_1d.png')],source=str(folder/'result.json'))


def catalog_inputs(config):
    root=Path(config['root']);sources=[root/'dev'/'diagnostics'/'valya_20261014',
        root/'dev'/'error_examples'/'audio_valya_20261014',root/'guitarset'/'prepared_precision_v2',
        root/'dev'/'experiments'/'dev_fp32_seed42_20261012']
    report_roots=sorted((root/'reports').glob('*'))
    files=sorted(p for base in sources+report_roots for p in base.rglob('*') if p.is_file() and p.suffix.lower() in ('.pdf','.png','.wav','.json','.html','.md')
                 and 'pdf_preview' not in p.parts and 'receipts' not in p.parts and not p.name.startswith('contact_'))
    return sources, report_roots, files


def lab_catalog(config, folder, monitor):
    root=Path(config['root']);sources,report_roots,files=catalog_inputs(config)
    monitor.update(total=len(files),unit='files',phase='Index existing laboratory artifacts')
    items=[]
    for i,p in enumerate(files):
        check_stop(monitor)
        items.append(dict(path=str(p),sha256=digest(p),bytes=p.stat().st_size,type=p.suffix[1:],
                          description='Аудио/ошибки' if 'error_examples' in p.parts else 'Подготовка GuitarSet' if 'guitarset' in p.parts else 'Завершенный Dev эксперимент/диагностика',
                          sources=[str(p.parent/'image_index.json')] if (p.parent/'image_index.json').exists() else [str(p.parent/'report.json')] if (p.parent/'report.json').exists() else [str(base) for base in sources+report_roots if p.is_relative_to(base)]))
        monitor.update(completed=i+1,current_file=str(p))
    clips=[x for x in items if x['type']=='wav' and 'error_examples' in Path(x['path']).parts]
    if len(clips)!=15:
        raise ValueError(f'Expected 15 existing audio clips, found {len(clips)}')
    atomic_json_save(dict(items=items,audio_clips=len(clips),current_lr_experiment='Running separately; deliberately not copied'),folder/'result.json')
    from html import escape
    html=['<!doctype html><meta charset="utf-8"><title>GuitarTabs: материалы лабораторной</title><h1>Материалы лабораторной</h1><p>Существующие результаты. LR=0.0003 пока обучается; отсутствующие эпохи не добавлены.</p>']
    for item in items:
        path=Path(item['path']);url=path.as_uri()
        html.append(f'<p>{escape(item["description"])}: <a href="{escape(url)}">{escape(str(path.relative_to(root)))}</a></p>')
        if item['type']=='wav':
            html.append(f'<audio controls preload="none" src="{escape(url)}"></audio>')
    (folder/'index.html').write_text('\n'.join(html),encoding='utf-8')
    baseline=read_json_snapshot(sources[-1]/'report.json')
    paragraphs=['Подборка содержит только существующие файлы. Исходники и checkpoint не скопированы и не изменены. index.html открывает документы и 15 аудиофрагментов, result.json содержит SHA-256 и источники для проверки.',
                'Завершенный исходный Dev-эксперимент: четыре модели, пять эпох, lr=0.001. Текущий опыт lr=0.0003 не включен как завершенный результат. Результаты прежних пилотов и benchmark остаются в своих каталогах; ссылки на их сводный отчет доступны в отдельном индексе ниже.',
                'Кривые диагностики и feature maps не доказывают детектирование тоник/обертонов. Аудиопримеры содержат промахи, ложные ноты и неверный лад, а не только удачные прогнозы. Слышимость отдельных нот требует прослушивания.']
    for row in baseline['reports']:
        if len(row['history'])!=5 or not row['complete']:
            raise ValueError('Reference experiment is not complete')
        values=[epoch['validation']['active_f1'] for epoch in row['history']]
        paragraphs.append(f"{row['model']}: Val active F1 по пяти эпохам: "+', '.join(f'{x:.4f}' for x in values)+'. Источник: оригинальный report.json.')
    write_markdown(folder,'Материалы лабораторной',paragraphs,[str(p) for p in sources+report_roots])
    return dict(title='Материалы лабораторной',text=paragraphs,images=[],source=str(folder/'result.json'))


def pinned_inputs(config):
    root=Path(config['root']);base=root/'dev'/'experiments'/'dev_fp32_seed42_20261012'
    identity=read_json_snapshot(base/'experiment.json')
    paths=[REPO/n for n in identity['code'] if n!='experiment_runner.py']
    paths += [REPO/n for n in ('dev_lr_trial.py','next_stage_report.py','workflow_lock.py')]
    paths += [Path(config['chunks'][0]['manifest']),root/'guitarset'/'prepared_precision_v2'/'manifest.json',
              root/'dev'/'error_examples'/'audio_valya_20261014'/'examples.json',REPO/'research_sources.json']
    paths += [base/name/f'{kind}_checkpoint.pt' for name in MODEL_ORDER for kind in ('best','last')]
    guitarset=read_json_snapshot(root/'guitarset'/'prepared_precision_v2'/'manifest.json')
    for row in guitarset['records']+guitarset['rejected']:
        paths += [Path(row[k+'_path']) for k in ('audio','annotation')]
        if row['accepted']:
            paths += [Path(row[k]['path']) for k in ('features','labels')]
    paths += catalog_inputs(config)[2]
    return {str(p):digest(p) for p in dict.fromkeys(paths)}


def reusable(folder, identity):
    path=folder/'complete.json'
    if not path.exists():
        return None
    saved=read_json_snapshot(path)
    if saved['identity']!=identity:
        raise ValueError('Research inputs/code changed; use a new attempt')
    if any(not Path(p).exists() or digest(p)!=value for p,value in saved['outputs'].items()):
        raise ValueError('Completed research outputs changed')
    return saved['section']


def worker(config, folder, monitor, task, identity):
    with resource_guard(monitor,config.get('reserve_gib',100)):
        reused=reusable(folder,identity)
        if reused:
            monitor.update(total=1,completed=1,phase='Verified completed task reused',unit='tasks')
            return
        section=globals()[task](config,folder,monitor)
        check_stop(monitor)
        outputs={str(p):digest(p) for p in folder.rglob('*') if p.is_file()}
        atomic_json_save(dict(identity=identity,outputs=outputs,section=section),folder/'complete.json')


def wait_children(children, parent):
    failure=None
    while any(p.poll() is None for p,_,_,_ in children):
        finished=sum(p.poll()==0 for p,_,_,_ in children)
        parent.update(completed=finished,total=4,unit='tasks',phase='Parallel CPU research preparation')
        if parent.stopping():
            failure=InterruptedError('Research queue stopped')
        for p,directory,_,_ in children:
            if p.poll() not in (None,0):
                failure=RuntimeError(f'Research child failed: {directory.name}, exit {p.returncode}')
        if failure:
            for p,directory,_,_ in children:
                if p.poll() is None:
                    (directory/'stop.request').touch()
            deadline=time.monotonic()+35
            while any(p.poll() is None for p,_,_,_ in children) and time.monotonic()<deadline:
                time.sleep(.2)
            for p,_,_,_ in children:
                if p.poll() is None:
                    p.terminate();p.wait()
            raise failure
        time.sleep(1)
    if any(p.returncode for p,_,_,_ in children):
        raise RuntimeError('Research child failed at completion')


def research_prepare(config, parent, attempt_id=None):
    attempt=attempt_id or datetime.now().strftime('research_%Y%m%d-%H%M%S')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',attempt):
        raise ValueError('Unsafe research attempt id')
    root=Path(config['root']);folder=root/'research'/attempt;folder.mkdir(parents=True,exist_ok=True)
    require_space(root,reserve_gib=config.get('reserve_gib',100))
    from workflow_lock import registry_guard
    # This read-only queue has its own lock; it does not bypass the GPU training lease.
    with registry_guard(root/'research'/'queue_lock'):
        parent.update(total=0,phase='Check protected source/checkpoint hashes')
        pins=pinned_inputs(config)
        identity=dict(inputs=pins,code=digest(__file__),config=config,cpu_threads=2,ram_limit_bytes=2*2**30)
        path=folder/'identity.json'
        if path.exists() and read_json_snapshot(path)!=identity:
            raise ValueError('Research attempt changed; select a new attempt')
        atomic_json_save(identity,path)
        parent.update(total=4,unit='tasks')
        children=[]
        try:
            for task in TASKS:
                check_stop(parent)
                directory=parent.directory/attempt/task;directory.mkdir(parents=True,exist_ok=True)
                (directory/'stop.request').unlink(missing_ok=True)
                target=folder/task;target.mkdir(exist_ok=True)
                out=(directory/'stdout.log').open('a',encoding='utf-8');err=(directory/'stderr.log').open('a',encoding='utf-8')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
                process=subprocess.Popen([sys.executable,str(Path(__file__)),'--worker',task,'--folder',str(target),
                    '--identity',str(path),'--monitor',str(directory)],stdout=out,stderr=err,env=env,cwd=REPO)
                children.append((process,directory,out,err))
            wait_children(children,parent)
            if pinned_inputs(config)!=pins:
                raise ValueError('Pinned research sources/checkpoints changed')
            sections=[reusable(folder/task,identity) for task in TASKS]
            if any(section is None for section in sections):
                raise ValueError('Research child disappeared without complete receipt')
            check_stop(parent);parent.update(completed=3,phase='Assemble combined PDF and index')
            from next_stage_report import pdf_report
            # Split diagrams onto separate pages to keep labels at their native 12 pt size.
            pdf_sections=[]
            for section in sections:
                pdf_sections.append(dict(title=section['title'],text=section['text'],images=[]))
                for image in section['images']:
                    pdf_sections.append(dict(title=Path(image).stem,text=['Схема предложения: модели пока не реализованы и не обучены.'],images=[image]))
            literature=read_json_snapshot(folder/'architecture_specs'/'sources.json')
            pdf_sections.append(dict(title='Источники и проверяемость',text=[
                'Оригинальные статьи и официальный код изучены, но новые 1D-схемы являются нашими адаптациями. Числа и контрольные суммы: result.json каждого подраздела; каталог аудио/картинок: lab_catalog/index.html.',
                *[s['id']+': '+s['url'] for s in literature],
                'Снимки официальных исходников закреплены по commit и SHA-256 в architecture_specs/sources.json. Защищенные модели, исходные данные и старые checkpoint остались неизменными. Текущее обучение имеет собственные изменяющиеся checkpoint, которые эта очередь не открывает.'
            ],images=[]))
            pdf_report(folder,'Parallel research preparation',pdf_sections)
            if pinned_inputs(config)!=pins:
                raise ValueError('Protected inputs changed during report export')
            atomic_json_save(dict(complete=True,attempt=attempt,report=str(folder/'REPORT.pdf'),tasks=TASKS,
                                  protected_inputs_unchanged=True,test_used=False,training_started=False),folder/'result.json')
            parent.update(completed=4,last_success=str(folder/'REPORT.pdf'))
        finally:
            for p,_,out,err in children:
                if p.poll() is None:
                    p.terminate();p.wait()
                out.close();err.close()
    from dev_training import project_event
    project_event(f'Research preparation {attempt} completed; CPU-only protocol/specs/catalog; GPU training untouched.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=TASKS,required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--identity',type=Path,required=True)
    parser.add_argument('--monitor',type=Path,required=True)
    args=parser.parse_args();identity=read_json_snapshot(args.identity)
    requested_stop=(args.monitor/'stop.request').exists()
    with Monitor(args.monitor,'research_'+args.worker,model=args.worker) as monitor:
        if requested_stop:
            raise InterruptedError('Stopped before research worker initialization')
        worker(identity['config'],args.folder,monitor,args.worker,identity)


if __name__=='__main__':
    main()
