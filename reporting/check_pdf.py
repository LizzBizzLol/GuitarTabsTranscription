"""Mechanical checks; record visual review only when explicitly supplied."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import pdfplumber
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--reviewed-pages',nargs='+',type=int)
    a=p.parse_args();pdf=a.output/'REPORT.pdf'
    receipt=json.loads((a.output/'render_receipt.json').read_text(encoding='utf-8'))
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest(pdf)==receipt['pdf_sha256'], 'PDF differs from render receipt'
    with pdfplumber.open(pdf) as doc:
        count=len(doc.pages)
        assert count==receipt['expected_pages'], 'Unexpected automatic page break'
        minimum=min(c['size'] for page in doc.pages for c in page.chars)
        assert minimum>=11
        assert all('\ufffd' not in page.extract_text() for page in doc.pages)
        assert all(30<=c['x0']<c['x1']<=page.width-30 for page in doc.pages for c in page.chars)
    result=dict(mechanical_pass=True,pages=count,min_text_points=minimum,pdf_sha256=digest(pdf),visual_qa_complete=False)
    if a.reviewed_pages is not None:
        assert sorted(a.reviewed_pages)==list(range(1,count+1)), 'Review every page exactly once'
        images=[a.output/'pages'/f'page-{i}.png' for i in range(1,count+1)]
        assert all(path.exists() for path in images)
        result.update(visual_qa_complete=True,review_method='Assistant viewed every Poppler PNG after the last content revision',
                      page_checks=[dict(page=i,path=str(path),sha256=digest(path),visually_reviewed=True) for i,path in enumerate(images,1)])
        (a.output/'pdf_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':main()
