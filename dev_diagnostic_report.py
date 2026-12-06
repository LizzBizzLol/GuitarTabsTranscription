"""Agg figures and a readable PDF sourced only from diagnostic JSON."""
from pathlib import Path
import json
from html import escape

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from audio_utils import atomic_json_save
from process_monitor import read_json_snapshot


ALIASES = {'TabCNNBaseline': 'Baseline', 'FullFrequencyUNet': 'Полный U-Net',
           'TruncatedFrequencyUNet': 'Усечённый U-Net', 'AdditiveFrequencyEncoder': 'Additive'}


def build_report(folder, training, results, monitor):
    from dev_diagnostics import read_only_eval, check_stop
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    from PIL import Image as PILImage
    import pymupdf

    folder = Path(folder)
    assets = folder / 'images'
    assets.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 12,
                         'axes.labelsize': 12, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})
    sources = read_json_snapshot(Path(__file__).with_name('dev_diagnostic_sources.json'))
    pdfmetrics.registerFont(TTFont('DiagnosticArial', 'C:/Windows/Fonts/arial.ttf'))
    pdfmetrics.registerFont(TTFont('DiagnosticBold', 'C:/Windows/Fonts/arialbd.ttf'))
    body = ParagraphStyle('body', fontName='DiagnosticArial', fontSize=11, leading=15, spaceAfter=9)
    heading = ParagraphStyle('heading', fontName='DiagnosticBold', fontSize=16, leading=20, spaceAfter=12)
    story, index = [], []
    exports = [k for k in results if k.endswith(('_best', '_last'))]
    monitor.update(total=len(exports), completed=0, unit='stages', phase='PNG + PDF')

    def p(text, title=False):
        story.append(Paragraph(text, heading if title else body))

    def page(title):
        if story:
            story.append(PageBreak())
        p(title, True)

    def image(path):
        with PILImage.open(path) as im:
            w, h = im.size
        story.append(Image(str(path), width=504, height=504 * h / w))
        story.append(Spacer(1, 8))

    def save(fig, name, source, description):
        check_stop(monitor)
        path = assets / (name + '.png')
        fig.savefig(path, dpi=160)
        plt.close(fig)
        index.append(dict(image=str(path.relative_to(folder)), source=source, description=description))
        return path

    def table(rows, widths):
        t = Table([[Paragraph(str(v), body) for v in r] for r in rows], colWidths=widths, hAlign='LEFT')
        t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e6edef')),
                              ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                              ('LINEBELOW', (0, 0), (-1, -1), .3, colors.lightgrey)]))
        story.append(t)
        story.append(Spacer(1, 10))

    page('GuitarTabs: диагностика после Dev-обучения')
    p('Отчёт для Лизы и Вали. Все модели: пять эпох, Adam lr=0,001, batch 256, FP32, seed 42. '
      'Здесь только чтение сохранённых best/last весов и оценка на полном Dev Val. Test и новое обучение не запускались.')
    audit = results['source_audit']
    p('Подтверждённые проверки', True)
    p('JAMS заново переведены в labels на текущей временной сетке для всех Train/Val-треков. '
      'Исходный и packed-вход сравнивались точно по всем кадрам. Проверены группы и точные дубли аудио/аннотаций. '
      'Свежие Log-Mel из аудио сверены с кэшем для трёх закреплённых Val-треков.')
    p('Свертки проходят по Mel-частотам одного кадра: вход [B,1,256], выход [B,6,26]. '
      'Кадры идут с шагом 16 мс, но каждый получен из окна 128 мс. Ноты размечаются на [onset, offset). '
      'Шесть Linear-голов независимы, энкодер общий; изменение архитектуры для шести прогнозов не требуется.')
    rows = [['Набор', 'Треки / группы', 'Кадры', 'Тишина']]
    for split, s in audit['stats'].items():
        rows.append([split, f"{s['tracks']} / {s['groups']}", s['frames'], f"{100*s['silence_ratio']:.2f}%"])
    table(rows, [74, 150, 150, 130])
    p('Распределение тишины и тембров не считается сбалансированным заранее. Целостная разметка не гарантирует '
      'идеального VST-синтеза. Эта проверка не доказывает, что каждая аннотированная нота действительно слышна.')
    p('Исходный эксперимент занял около 7 ч 17 мин. В таблицах далее указано отдельное измеренное время '
      'обучения каждой модели; оно включает загрузчик, а не только CUDA-ядра.')

    page('Train и Val: распределение классов')
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), layout='constrained')
    for ax, split in zip(axes, ('train', 'val')):
        counts = np.array(audit['stats'][split]['counts'])
        normalized = counts[:, :25] / np.maximum(counts[:, :25].sum(1, keepdims=True), 1)
        im = ax.imshow(normalized, aspect='auto', cmap='viridis', vmin=0,
                       vmax=max(np.max(np.array(audit['stats'][s]['counts'])[:, :25] /
                                       np.maximum(np.array(audit['stats'][s]['counts'])[:, :25].sum(1, keepdims=True), 1))
                                for s in ('train', 'val')))
        ax.set(title=split, xlabel='Лад (без тишины)', ylabel='Струна', yticks=range(6), yticklabels=range(6, 0, -1))
        fig.colorbar(im, ax=ax, label='Доля звучащих')
    image(save(fig, 'train_val_frets', 'source_audit.json', 'Per-string sounding fret distribution'))
    for split in ('train', 'val'):
        s = audit['stats'][split]
        p(f"{split}: {len(s['timbres'])} тембров; {len([d for d in audit['duplicates']['audio'] if d[0]['split']==split])} групп точных дублей аудио. Полный состав тембров, длительности по сетке и дубли: source_audit.json.")
    p('Разница распределений - возможный фактор переноса, не доказательство единственной причины снижения Val F1.')

    frames = results['frames']
    for i, frame in enumerate(frames):
        page(f'Покадровый вход: Val-пример {i+1}')
        p(escape(frame['metadata']['group_id']))
        p(f"Центральный кадр {frame['metadata']['frame']}; время {frame['metadata']['frame']*.016:.3f} с. Вокруг него до 8 кадров с каждой стороны. Класс 25 означает тишину.")
        fig, axes = plt.subplots(2, 1, figsize=(7, 5), layout='constrained')
        f = np.array(frame['features'])
        im = axes[0].imshow(f.T, aspect='auto', origin='lower', extent=(frame['times'][0], frame['times'][-1], 0, 256))
        axes[0].set(xlabel='Время, с', ylabel='Mel-бин', title='Log-Mel соседних кадров')
        fig.colorbar(im, ax=axes[0], label='Log10 амплитуды')
        axes[1].plot(f[frame['center_index']])
        axes[1].set(xlabel='Mel-бин', ylabel='Log10 амплитуды', title='Один входной кадр')
        image(save(fig, f'frame_{i}', 'frames.json', 'Neighbourhood and central Log-Mel frame'))
        table([['Струна', 'Истинный лад']] + [[6-j, frame['targets'][frame['center_index']][j]] for j in range(6)], [120, 384])

    for ordinal, key in enumerate(exports):
        result = results[key]
        name, kind = result['model'], result['kind']
        alias = ALIASES[name]
        # Export all examples for both checkpoint types, even when only representative images enter PDF.
        for i, example in enumerate(result['examples']):
            values = np.array(example['occlusion']['delta_logit'])
            fig, ax = plt.subplots(figsize=(7, 2.6), layout='constrained')
            bound = max(abs(values).max(), 1e-8)
            im = ax.imshow(values, aspect='auto', cmap='coolwarm', vmin=-bound, vmax=bound,
                           extent=(0, 256, 6.5, .5))
            ax.set(xlabel='Маскируемый Mel-диапазон', ylabel='Струна', yticks=range(1, 7), yticklabels=range(6, 0, -1))
            fig.colorbar(im, ax=ax, label='Изменение logit')
            save(fig, f'{key}_occlusion_{i}', key+'.json', 'Signed fixed-class logit influence, 32 x 8 Mel bins')
            fig, axes = plt.subplots(2, 1, figsize=(7, 4.5), layout='constrained')
            for ax, (layer, value) in zip(axes, example['activations'].items()):
                im = ax.imshow(value, aspect='auto', origin='lower', cmap='viridis')
                ax.set(title=layer, xlabel='Позиция в карте', ylabel='Канал')
                fig.colorbar(im, ax=ax, label='Активация')
            save(fig, f'{key}_features_{i}', key+'.json', 'First/deep activations, independent scales')
            fig, axes = plt.subplots(2, 1, figsize=(7, 3.6), layout='constrained')
            for ax, field, title in zip(axes, ('targets', 'predictions'), ('Разметка', 'Прогноз')):
                values = np.array(example[field]).T
                ax.imshow(values, aspect='auto', vmin=0, vmax=25, cmap='viridis')
                ax.set(title=title, ylabel='Струна', yticks=range(6), yticklabels=range(6, 0, -1),
                       xticks=[0, len(example['frames'])//2, len(example['frames'])-1],
                       xticklabels=[example['frames'][0], example['frames'][len(example['frames'])//2], example['frames'][-1]])
                for s in range(6):
                    for t in range(len(example['frames'])):
                        ax.text(t, s, '-' if values[s,t]==25 else str(values[s,t]), ha='center', va='center', fontsize=12,
                                color='black' if values[s,t]>=15 else 'white')
            axes[1].set_xlabel('Индекс кадра; "-" означает тишину')
            save(fig, f'{key}_tab_{i}', key+'.json', 'Target and prediction for adjacent frames')
        fig, axes = plt.subplots(3, 2, figsize=(7, 7), layout='constrained')
        for ax, s, raw in zip(axes.flat, range(6, 0, -1), result['metrics']['confusion']):
            c = np.array(raw)
            normalized = c / np.maximum(c.sum(1, keepdims=True), 1)
            ax.imshow(normalized, vmin=0, vmax=1, cmap='viridis', aspect='auto')
            ax.set(title=f'Струна {s}', xlabel='Прогноз', ylabel='Истина', xticks=[0,12,25], yticks=[0,12,25])
        save(fig, key+'_confusion', key+'.json', 'Row-normalized confusion; 25 is silence, empty rows zero')
        monitor.update(completed=ordinal + 1, model=name, phase=kind)
        if kind != 'best':
            continue
        page(alias + ': ошибки по струнам')
        train = next(r for r in training['reports'] if r['model'] == name)
        last = results[name+'_last']['metrics']
        p(f"Best: эпоха {result['epoch']}, Val F1 {result['metrics']['aggregate']['active_f1']:.4f}; last: {last['aggregate']['active_f1']:.4f}. Обучение пяти эпох: {train['runtime']['phases']['training']/60:.1f} мин; Val: {train['runtime']['phases']['validation']:.1f} с.")
        table([['Струна', 'Precision', 'Recall', 'F1', 'Accuracy*']] +
              [[s['string'], f"{s['precision']:.3f}", f"{s['recall']:.3f}", f"{s['active_f1']:.3f}", f"{s['non_silent_accuracy']:.3f}"]
               for s in result['metrics']['strings']], [70,110,100,100,124])
        p('*Accuracy только на звучащих targets. Тишина не считается положительной нотой. Неверный звучащий лад считается одновременно FP и FN.')
        table([['Ошибка', 'Best', 'Last']] + [[label, result['metrics']['aggregate'][field], last['aggregate'][field]]
               for field,label in [('missed_note','Пропуск ноты'),('false_note','Ложная нота в тишине'),('wrong_fret','Неверный лад')]], [270,117,117])
        image(assets/(key+'_tab_0.png'))
        page(alias + ': влияние частот и активации')
        p('Показан первый закреплённый Val-пример. Другие два и last checkpoint доступны в индексе PNG. Маскируем 32 диапазона по 8 Mel-бинов значением -5.')
        image(assets/(key+'_occlusion_0.png'))
        p('Класс каждой головы фиксирован по исходному argmax, включая тишину. Красный: маскирование уменьшило его logit; синий: увеличило. Это вмешательство вне обычного распределения, не доказательство слышимого обертона.')
        image(assets/(key+'_features_0.png'))
        p('Общие каналы энкодера не принадлежат конкретной струне. Глубокая ось не является точной физической частотой. Шкалы двух карт независимы.')

    page('Литература и кандидаты архитектур')
    p('TabCNN: что подтвердилось', True)
    p('Оригинал: 8 эпох, batch 128, Adadelta, начальный lr 1,0; CQT 192 бина, контекст 9, 2D-свертки, '
      '21 класс на струну. Авторы отмечают переобучение при более долгом обучении. В открытом коде - фиксированный бюджет, без callback ранней остановки.')
    p('У нас: 5 эпох, batch 256, Adam 0,001; Log-Mel 256, контекст 1, 1D-свертки, 26 классов, '
      'вес тишины 0,1 и другой split. Поэтому наш baseline не точное воспроизведение TabCNN, а чужой F1 и бюджет нельзя переносить напрямую.')
    for key in ('paper','code'):
        url=sources['tabcnn'][key]
        p(f'<link href="{url}" color="blue">TabCNN: {key}</link>')
    p('U-Net++, LinkNet', True)
    p('Это реальные исследовательские архитектуры, но исходные работы относятся к сегментации изображений, '
      'не к нашей покадровой транскрипции. U-Net++ использует вложенные плотные skip-пути; LinkNet - encoder-decoder. '
      'Наш additive encoder использует сложение, но не является полным LinkNet. Новые варианты сейчас не реализуются.')
    for candidate in sources['architecture_candidates']:
        p(f'<link href="{candidate["source"]}" color="blue">{candidate["name"]}: оригинальная работа</link>')
    p('Не установлено, какую конкретную гитарную U-Net обучали до 100 эпох с критерием остановки. '
      'Ссылка у Вали запрошена, сейчас недоступна. Это не означает отсутствие результатов по U-Net.')
    page('GuitarSet и дальнейшие эксперименты')
    gs=sources['guitarset']
    p('GuitarSet: исследование, без загрузки', True)
    p('Официальный набор: CC BY 4.0. Mic-аудио: 656 927 981 байт, аннотации: 39 132 574 байт. '
      'Все варианты аудио вместе не обязательны: для будущего опыта достаточно сначала рассмотреть mono-mic + annotation.')
    p('JAMS содержит note_midi/pitch_midi и pitch_contour со временем в секундах, а не SynthTab note_tab в тиках. '
      'Нужен отдельный конвертер с явной привязкой струн, вычитанием открытого строя, проверкой лада/конфликтов. '
      'Официальный helper использует индексы 0..5 для E-A-D-G-B-e. В наборе известны ошибки тайминга и дубли нот.')
    p('Предварительный бюджет mic + annotation: 0,696 ГБ архивов; около 0,724 ГБ кэша при 360 записях по 30 с. '
      'Это оценка, не измеренные длительности. Начальный запас под набор: 4 ГиБ плюс обязательный свободный резерв 100 ГиБ. '
      'Перед загрузкой пересчитать распаковку и кэш по фактическим данным.')
    p(f'<link href="{gs["record"]}" color="blue">Официальный GuitarSet</link>; '
      f'<link href="{gs["annotation_code"]}" color="blue">Helper аннотаций</link>; '
      f'<link href="{gs["known_errors"]}" color="blue">Известные ошибки</link>.')
    p('Следующий эксперимент - предложение, не запуск', True)
    p('Сначала исправлять только подтверждённые ошибки данных/кода. Если таких ошибок не найдено, '
      'сравнить Adam lr=0,0003 с исходным 0,001 при тех же пяти эпохах и условиях всех четырёх моделей. '
      'Затем отдельно оценить регуляризацию или раннюю остановку; не менять одновременно optimizer, batch и архитектуру. '
      'Каждый опыт получает новый id и согласованный бюджет. U-Net++ и LinkNet - отдельные будущие архитектурные эксперименты.')
    p('Рост Val loss - наблюдение, совместимое с переобучением, не доказательство его единственной причины. '
      'Продолжение до 100 эпох, Test, Full, GOAT и платная GPU-аренда сейчас не запускались.')
    p('Источники: identity.json, source_audit.json, frames.json, восемь *_best/last.json, '
      'image_index.json и dev_diagnostic_sources.json. Для каждого PNG индекс содержит точный JSON-источник.')

    pdf = folder/'Diagnostics_Valya.pdf'
    def footer(canvas, doc):
        canvas.setFont('DiagnosticArial', 11)
        canvas.drawString(42,23,'GuitarTabs | Dev diagnostics | '+folder.name)
        canvas.drawRightString(A4[0]-42,23,str(doc.page))
    SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=42,rightMargin=42,topMargin=36,bottomMargin=42).build(
        story, onFirstPage=footer, onLaterPages=footer)
    atomic_json_save(index, folder/'image_index.json')
    atomic_json_save(sources, folder/'sources.json')
    (folder/'INDEX.md').write_text('# Dev diagnostics\n\nDiagnostics_Valya.pdf: readable report.\n\n'+
        '\n'.join(f"- {r['image']}: {r['description']}; source: {r['source']}" for r in index)+'\n', encoding='utf-8')
    with pymupdf.open(pdf) as doc:
        sizes=[s['size'] for pg in doc for b in pg.get_text('dict')['blocks'] if 'lines' in b
               for line in b['lines'] for s in line['spans']]
        if min(sizes)<10.99:
            raise ValueError('PDF contains text smaller than 11 pt')
        preview=folder/'pdf_preview'
        preview.mkdir(exist_ok=True)
        for i, pg in enumerate(doc):
            pg.get_pixmap(matrix=pymupdf.Matrix(1,1)).save(preview/f'page_{i+1:02d}.png')
        count=len(doc)
    return dict(pdf=str(pdf), pages=count, minimum_font=min(sizes), images=len(index),
                visual_review='pending agent inspection of rendered pages', unresolved=sources['unresolved'])
