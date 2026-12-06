"""One JSON-to-PDF/Markdown renderer for project reports. No model execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

SECTIONS = {
    'research': ('summary', 'protocol', 'architecture', 'data', 'results', 'cost', 'limitations', 'sources'),
    'architecture': ('overview', 'pointwise', 'bidirectional', 'mamba_block', 'windows'),
}
STYLE = dict(body_size=11.5, minimum_size=11, heading_size=18, leading=15,
             margin=42, accent='#176b82', text='#222222', table_fill='#e5eff2')


def validate(spec):
    if spec.get('schema_version') != 1 or spec.get('kind') not in SECTIONS:
        raise ValueError('Expected schema_version=1 and kind=research/architecture')
    if not isinstance(spec.get('title'), str) or not spec['title'].strip():
        raise ValueError('Report title is required')
    pages = spec.get('pages', [])
    order = SECTIONS[spec['kind']]
    seen = []
    for page in pages:
        section = page.get('section')
        if section not in order or not page.get('title'):
            raise ValueError('Unknown section or missing page title')
        if not seen or section != seen[-1]:
            seen.append(section)
        if not page.get('blocks'):
            raise ValueError('Each page requires explicit content')
        for block in page['blocks']:
            kind = block.get('type')
            if kind == 'text' and isinstance(block.get('text'), str):
                continue
            if kind == 'figure' and block.get('path') and block.get('source') and block.get('caption'):
                continue
            if kind == 'table' and block.get('rows') and block.get('source'):
                n = len(block['rows'][0])
                if n and all(len(row) == n for row in block['rows']):
                    continue
            raise ValueError('Invalid block; figures/tables need explicit sources')
    if tuple(seen) != order:
        raise ValueError('Required section order: ' + ', '.join(order))
    if not spec.get('sources'):
        raise ValueError('Source index is required')
    return spec


def render(spec, output, *, base_dir=None):
    """Write layout receipts, never claim visual QA without a human/model review."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle
    validate(spec)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    base_dir = Path(base_dir or '.')
    font_dir = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
    pdfmetrics.registerFont(TTFont('ReportBody', str(font_dir / 'arial.ttf')))
    pdfmetrics.registerFont(TTFont('ReportBold', str(font_dir / 'arialbd.ttf')))
    body = ParagraphStyle('Body', fontName='ReportBody', fontSize=STYLE['body_size'], leading=STYLE['leading'], textColor=colors.HexColor(STYLE['text']), spaceAfter=7)
    title = ParagraphStyle('Title', parent=body, fontName='ReportBold', fontSize=STYLE['heading_size'], leading=22, spaceAfter=10)
    width, height = landscape(A4)
    inner = width - 2 * STYLE['margin']
    story = []; markdown = ['# ' + spec['title'], spec.get('subtitle', '')]
    image_sources = []
    for index, page in enumerate(spec['pages']):
        if index: story.append(PageBreak())
        story.append(Paragraph(escape(page['title']), title)); markdown.append('## ' + page['title'])
        for block in page['blocks']:
            if block['type'] == 'text':
                story.append(Paragraph(escape(block['text']), body)); markdown.append(block['text'])
            elif block['type'] == 'figure':
                path = Path(block['path'])
                if not path.is_absolute(): path = base_dir / path
                image = Image(str(path))
                ratio = min(inner / image.imageWidth, block.get('height', 335) / image.imageHeight)
                image.drawWidth = image.imageWidth * ratio; image.drawHeight = image.imageHeight * ratio
                story.extend([image, Spacer(1, 6), Paragraph(escape(block['caption']), body)])
                markdown.extend([f"![{block['caption']}]({path.resolve().as_posix()})", 'Источник: ' + block['source']])
                image_sources.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source=block['source']))
            else:
                rows = block['rows']
                t = Table([[Paragraph(escape(str(v)), body) for v in row] for row in rows], colWidths=[inner/len(rows[0])]*len(rows[0]))
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(STYLE['table_fill'])),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,-1),.25,colors.HexColor('#cdd7db'))]))
                story.extend([t, Spacer(1, 7)])
                md = ['| ' + ' | '.join(map(str,row)) + ' |' for row in rows]
                md.insert(1, '| ' + ' | '.join('---' for _ in rows[0]) + ' |')
                markdown.extend(md + ['Источник: ' + block['source']])

    def decorate(canvas, doc):
        if doc.page > len(spec['pages']):
            raise ValueError('Page overflow: shorten content, never shrink text')
        canvas.setStrokeColor(colors.HexColor(STYLE['accent'])); canvas.setLineWidth(1.4)
        canvas.line(STYLE['margin'], height-28, width-STYLE['margin'], height-28)
        canvas.setFont('ReportBody', 11); canvas.setFillColor(colors.HexColor('#555555'))
        canvas.drawString(STYLE['margin'], 20, spec.get('footer', 'GuitarTabsTranscription / report standard v1'))
        canvas.drawRightString(width-STYLE['margin'], 20, f'{doc.page} / {len(spec["pages"])}')

    pdf = output/'REPORT.pdf'
    doc = SimpleDocTemplate(str(pdf), pagesize=(width,height), leftMargin=STYLE['margin'], rightMargin=STYLE['margin'], topMargin=40, bottomMargin=37, title=spec['title'], author='GuitarTabsTranscription')
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    (output/'REPORT.md').write_text('\n\n'.join(markdown)+'\n', encoding='utf-8')
    (output/'report_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    receipt=dict(schema_version=1, style=STYLE, expected_pages=len(spec['pages']), visual_qa_complete=False,
                 pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(), sources=spec['sources'], figures=image_sources)
    (output/'render_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); render(json.loads(a.spec.read_text(encoding='utf-8')),a.output,base_dir=a.spec.parent)


if __name__ == '__main__': main()
