"""Code-grounded GOAT diagrams and an architecture appendix, CPU only."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

from .common import render

PROJECT=Path(__file__).resolve().parents[1]
RUN=Path(r'D:\DATA\GuitarTabsTranscription\goat\goat_mamba_20261021\training_graphs_v3')
FROZEN='#edf0f2'; TRAIN='#e2f0ed'; MAMBA='#f7e6ea'; EDGE='#324752'


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def architecture_contract():
    core=PROJECT/'goat_stage/training/core.py'
    tree=ast.parse(core.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TemporalHead')
    calls=[n for n in ast.walk(cls) if isinstance(n,ast.Call)]
    configs=[{kw.arg:ast.literal_eval(kw.value) for kw in n.keywords} for n in calls if isinstance(n.func,ast.Name) and n.func.id=='mamba_class']
    assert len(configs)==2 and all(v==dict(d_model=128,d_state=16,d_conv=4,expand=2) for v in configs)
    assert sum(isinstance(n.func,ast.Name) and n.func.id=='range' and ast.literal_eval(n.args[0])==2 for n in calls)==4
    text=ast.get_source_segment(core.read_text(encoding='utf-8'),cls)
    for fragment in ('nn.Linear(features,128)','nn.LayerNorm(128)','nn.Linear(256 if mamba else 128,26)','range(6)','forward+self.dropout(layer(norm(forward)))','reverse.flip(1)'):
        assert fragment in text, 'Architecture changed; update diagrams: '+fragment
    registry=json.loads((RUN/'registration.json').read_text())
    assert digest(core)==registry['code'][str(core)]
    selection=json.loads((RUN/'final_selection.json').read_text())
    assert selection['request']['window']==33 and selection['request']['feature_dim']==1792
    sources=[]
    for p in [core,PROJECT/'goat_stage/training/graph_backend.py',PROJECT/'goat_stage/training/official_backend.py',RUN/'final_selection.json',RUN/'frozen_registry.json',RUN/'registration.json']:
        sources.append(dict(path=str(p),sha256=digest(p)))
    official='/opt/goat/lib/python3.12/site-packages/mamba_ssm/modules/mamba_simple.py'
    raw=subprocess.run(['wsl','-d','GOAT-Ubuntu-24.04','--exec','cat',official],capture_output=True,check=True).stdout
    for fragment in (b'self.d_inner * 2',b'kernel_size=d_conv',b'self.dt_rank + self.d_state * 2',b'out = self.out_proj(y)'):
        assert fragment in raw
    sources.append(dict(path='WSL GOAT-Ubuntu-24.04:'+official,sha256=hashlib.sha256(raw).hexdigest()))
    return dict(input_mel=256,feature_dim=1792,adapter_dim=128,mamba_inner=256,
                mamba_in_projection=512,d_state=16,d_conv=4,expand=2,blocks_per_direction=2,
                strings=6,classes=26,dropout=.1,selected_window=33,pointwise_input_window=65,
                core_targets=17,sources=sources)


def figures(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
    path=output/'figures';path.mkdir(parents=True,exist_ok=True)
    objects=[]

    def start():
        nonlocal objects
        objects=[]
        f,ax=plt.subplots(figsize=(10.35,5.0))
        f.subplots_adjust(left=.005,right=.995,bottom=.01,top=.99)
        ax.set_xlim(0,100);ax.set_ylim(0,49);ax.axis('off')
        return f,ax

    def box(ax,x,y,w,h,text,color=TRAIN,size=12):
        p=Rectangle((x,y),w,h,facecolor=color,edgecolor=EDGE,linewidth=1.2)
        ax.add_patch(p)
        t=ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.3,color='#1d3038')
        objects.append((p,t))

    def arrow(ax,a,b,points=None,label=None):
        if points:
            pts=[a,*points,b]
            for p,q in zip(pts[:-2],pts[1:-1]):ax.plot([p[0],q[0]],[p[1],q[1]],color=EDGE,lw=1.2)
            a=pts[-2]
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color=EDGE,lw=1.2))
        if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+1.5,label,ha='center',fontsize=12)

    def note(ax,x,y,text,size=12,ha='center'):
        ax.text(x,y,text,ha=ha,va='center',fontsize=size,linespacing=1.35,color='#263d49')

    def save(f,name):
        f.canvas.draw();renderer=f.canvas.get_renderer()
        for p,t in objects:
            a=p.get_window_extent(renderer);b=t.get_window_extent(renderer)
            assert a.x0+2<=b.x0 and b.x1<=a.x1-2 and a.y0+2<=b.y0 and b.y1<=a.y1-2, (name,t.get_text())
        f.savefig(path/(name+'.png'),dpi=180,facecolor='white')
        f.savefig(path/(name+'.svg'),facecolor='white')
        plt.close(f)

    f,ax=start()
    box(ax,1,38,16,8,'Аудио\nDI / amp',FROZEN)
    box(ax,23,38,19,8,'Log-Mel\n[B, T, 256]',FROZEN)
    box(ax,48,38,24,8,'Frozen backbone\nкадр за кадром',FROZEN)
    box(ax,78,38,21,8,'Признаки z\n[B, T, D]',FROZEN)
    for a,b in [((17,42),(23,42)),((42,42),(48,42)),((72,42),(78,42))]:arrow(ax,a,b)
    arrow(ax,(88.5,38),(24,30),points=[(88.5,34),(24,34)])
    arrow(ax,(88.5,38),(76,30),points=[(88.5,34),(76,34)])
    box(ax,2,21,44,9,'POINTWISE\nLinear(D,128) → LayerNorm → Dropout',TRAIN)
    box(ax,54,21,44,9,'BIDIRECTIONAL MAMBA\nAdapter128 → 2 блока в каждом направлении',MAMBA)
    arrow(ax,(24,21),(24,16));arrow(ax,(76,21),(76,16))
    box(ax,2,6,44,10,'6 независимых Linear(128,26)\n[B, T, 6, 26] → центральные17 targets',TRAIN)
    box(ax,54,6,44,10,'Concat128+128 → 6 × Linear(256,26)\n[B, T, 6, 26] → центральные17 targets',MAMBA)
    note(ax,50,2,'Серое: заморожено / кэшировано. Цветное: обучаемые головы. Общий тип адаптера, но НЕ общие веса.',11.5)
    save(f,'01_overview')

    f,ax=start()
    box(ax,1,37,41,9,'Признак одного кадра z[t]\nдля Truncated: D=1792',FROZEN)
    box(ax,1,25,41,8,'Linear(1792,128) → LayerNorm128',TRAIN)
    box(ax,1,14,41,8,'Dropout(p=0,1)\nтолько во время train',TRAIN)
    box(ax,1,1,41,10,'6 × Linear(128,26) → logits[6,26]\nargmax по классам → 6 ладов/тишина',TRAIN)
    for a,b in [((21.5,37),(21.5,33)),((21.5,25),(21.5,22)),((21.5,14),(21.5,11))]:arrow(ax,a,b)
    for x,lab in [(51,'t-1'),(67,'t'),(83,'t+1')]:
        box(ax,x,36,14,7,'z['+lab+']',FROZEN)
        box(ax,x,22,14,8,'Одна\nфункция f',TRAIN)
        box(ax,x,9,14,7,'y['+lab+']',TRAIN)
        arrow(ax,(x+7,36),(x+7,30));arrow(ax,(x+7,22),(x+7,16))
    note(ax,75,3,'Нет стрелок между кадрами.\nLayerNorm нормирует признаки, не время.',12)
    save(f,'02_pointwise')

    f,ax=start()
    box(ax,30,40,40,8,'Признаки → Linear(D,128) → LN\nh: [B,T,128]',TRAIN)
    arrow(ax,(40,40),(22,35),points=[(22,40)])
    arrow(ax,(60,40),(78,37),points=[(78,40)])
    box(ax,3,26,38,9,'Прямое время →\nResidual Mamba-блок1 (128→128)',MAMBA)
    box(ax,3,13,38,9,'Residual Mamba-блок2 (128→128)\nF: [B,T,128]',MAMBA)
    arrow(ax,(22,26),(22,22))
    box(ax,59,31,38,6,'flip времени: t=T-1,…,0',FROZEN)
    arrow(ax,(78,31),(78,28))
    box(ax,59,21,38,7,'Обратный Residual-блок1',MAMBA)
    arrow(ax,(78,21),(78,18))
    box(ax,59,11,38,7,'Обратный Residual-блок2',MAMBA)
    arrow(ax,(78,11),(78,8))
    box(ax,59,2,38,6,'flip обратно: R[t] выровнен с F[t]',FROZEN)
    box(ax,2,0,49,9,'Concat(F[t],R[t]) = 256\n6 × Linear(256,26) → logits[B,T,6,26]',MAMBA)
    arrow(ax,(22,13),(22,9));arrow(ax,(59,5),(51,5))
    note(ax,48,34,'Две\nветви',11.5)
    save(f,'03_bidirectional')

    f,ax=start()
    box(ax,1,38,10,7,'h',FROZEN)
    box(ax,17,38,14,7,'LayerNorm',TRAIN)
    box(ax,37,38,18,7,'Mamba-1',MAMBA)
    box(ax,61,38,17,7,'Dropout0,1',TRAIN)
    box(ax,85,38,13,7,'+ h',TRAIN)
    for a,b in [((11,41.5),(17,41.5)),((31,41.5),(37,41.5)),((55,41.5),(61,41.5)),((78,41.5),(85,41.5))]:arrow(ax,a,b)
    arrow(ax,(6,45),(91.5,45),points=[(6,48),(91.5,48)])
    note(ax,50,35,'h′ = h + Dropout(Mamba(LayerNorm(h)))',11.5)
    note(ax,50,32,'Mamba-1: d_model=128, expand=2 → 256 внутренних каналов; d_state=16, d_conv=4',12)
    box(ax,1,18,22,10,'in_proj\n128 → 512\nsplit: x256 и z256',MAMBA)
    box(ax,29,20,19,8,'x: depthwise\ncausal Conv1d(4)\n+ SiLU',MAMBA)
    box(ax,54,18,24,12,'Selective SSM scan\nΔ, B, C зависят от x\nstate16 на канал\n+ skip D · x',MAMBA)
    box(ax,84,18,15,10,'Gate\n× SiLU(z)',MAMBA)
    arrow(ax,(23,24),(29,24));arrow(ax,(48,24),(54,24));arrow(ax,(78,24),(84,24))
    box(ax,29,3,25,8,'z: ветвь управления\n[B,T,256]',MAMBA)
    arrow(ax,(12,18),(29,7),points=[(12,7)])
    arrow(ax,(54,7),(84,21),points=[(70,7),(70,14),(82,14),(82,21)])
    box(ax,80,1,19,9,'out_proj\n256 → 128',MAMBA)
    arrow(ax,(91.5,18),(91.5,10))
    save(f,'04_mamba_block')

    f,ax=start()
    note(ax,50,45,'Выбрано по Val: окно T=33. На выходе используем только 17 центральных кадров.',13)
    left=3;cell=94/33
    for i in range(33):
        color=TRAIN if 8<=i<25 else FROZEN
        ax.add_patch(Rectangle((left+i*cell,28),cell,9,facecolor=color,edgecolor=EDGE,lw=.55))
        if i in (0,7,8,16,24,25,32):note(ax,left+(i+.5)*cell,25,str(i),11.5)
    note(ax,3+4*cell,41,'8 кадров контекста',12)
    note(ax,3+16.5*cell,41,'17 целевых кадров',12)
    note(ax,3+29*cell,41,'8 кадров контекста',12)
    arrow(ax,(3+8*cell,28),(3+8*cell,20));arrow(ax,(3+25*cell,28),(3+25*cell,20))
    box(ax,3+8*cell,12,17*cell,8,'Crop [8:25]\n[B,17,6,26] logits',TRAIN)
    note(ax,50,6,'26 классов: лады 0–24 и тишина 25. Unknown 255 только в targets и исключён маской.',12)
    note(ax,50,1,'Край записи: повтор крайних features; padding targets masked. Состояние каждого окна начинается заново.',11.5)
    save(f,'05_windows')
    return path


def build(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    contract=architecture_contract()
    path=figures(output)
    captions=[
        'Общий замороженный encoder создаёт покадровый кэш. D=1024 для TabCNNBaseline, 256 для FullFrequencyUNet, 1792 для TruncatedFrequencyUNet. Головы и их адаптеры обучаются независимо; веса и BN encoder заморожены, его Dropout выключен.',
        'Pointwise: y[t]=f(z[t]); соседние кадры не участвуют. В код подаётся T65 ради общего batch/crop-процесса, но это не создаёт смешивания по времени. Dropout выключен при eval. Шесть классификаторов предсказывают струны 1–6; sigmoid и обратной подачи прогнозов нет.',
        'Каждая ветвь имеет собственные веса и два residual-блока. Обратная ветвь читает перевёрнутое время и разворачивается обратно перед concat. Поэтому выход для t учитывает прошлое и будущее внутри окна. Это offline bidirectional-схема, не потоковая Mamba и не четыре последовательных блока одной ветви.',
        'Один блок сохраняет 128 признаков. Внутреннее расширение 256 не равно размеру выхода; 512 - две ветви x/z вместе. SSM state16 - состояние на внутренний канал. Здесь Δ, B, C - параметры SSM, а не размеры тензора. Reference/CUDA Graphs не меняют архитектуру; это не предобученная языковая модель.',
        'Срез 17 targets указан для T33; для T65 он [24:41]. Соседние блоки покрывают targets без повторов. Pointwise использует ту же схему targets, но каждый выход зависит только от своего z[t]. T1-контроль сбрасывает состояние на каждом target. Маски относятся к цели, не являются входом модели.',
    ]
    sections=['overview','pointwise','bidirectional','mamba_block','windows']
    titles=['1. Общая схема: что сравнивается','2. Pointwise: каждый кадр отдельно','3. Mamba: два направления по два блока','4. Что находится внутри Mamba-блока','5. Окно, маски и форма выхода']
    spec=dict(schema_version=1,kind='architecture',title='GOAT: архитектуры pointwise и Mamba',subtitle='По фактическому коду завершённого опыта, без нового обучения',footer='GOAT / 25.10.2026 / B: batch, T: кадры, D: признаки / logits: оценки классов до argmax',sources=contract['sources'],pages=[])
    for i,(section,title,caption) in enumerate(zip(sections,titles,captions),1):
        image=next(path.glob(f'{i:02d}_*.png'))
        spec['pages'].append(dict(section=section,title=title,blocks=[dict(type='figure',path=str(image.resolve()),height=360,caption=caption,source='core.py: FrozenFeatures / TemporalHead / head_forward / SequenceBlocks; official mamba_simple.py; SHA in sources.json')]))
    (output/'architecture_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'sources.json').write_text(json.dumps(contract['sources'],ensure_ascii=False,indent=2),encoding='utf-8')
    return render(spec,output)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.output),ensure_ascii=True))


if __name__ == '__main__': main()
