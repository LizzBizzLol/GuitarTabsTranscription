import copy
import json
from pathlib import Path
import unittest
import tempfile
from reporting.common import STYLE, validate, render


class ReportContractTests(unittest.TestCase):
    def setUp(self):
        self.spec=json.loads((Path(__file__).parents[1]/'reporting/research_template.json').read_text(encoding='utf-8'))

    def test_template_and_fonts(self):
        validate(self.spec)
        self.assertGreaterEqual(STYLE['body_size'],11)
        self.assertGreaterEqual(STYLE['minimum_size'],11)

    def test_order_cannot_drift(self):
        self.spec['pages'][0],self.spec['pages'][1]=self.spec['pages'][1],self.spec['pages'][0]
        with self.assertRaises(ValueError): validate(self.spec)

    def test_missing_section_is_explicit_error(self):
        self.spec['pages'].pop()
        with self.assertRaises(ValueError): validate(self.spec)

    def test_continuation_page_allowed(self):
        self.spec['pages'].insert(1,copy.deepcopy(self.spec['pages'][0]))
        validate(self.spec)

    def test_figure_needs_source(self):
        self.spec['pages'][0]['blocks']=[dict(type='figure',path='figure.png',caption='Example')]
        with self.assertRaises(ValueError): validate(self.spec)

    def test_ragged_table_rejected(self):
        self.spec['pages'][0]['blocks']=[dict(type='table',rows=[['a','b'],['c']],source='report.json')]
        with self.assertRaises(ValueError): validate(self.spec)

    def test_shared_renderer_outputs_and_does_not_claim_visual_qa(self):
        with tempfile.TemporaryDirectory() as folder:
            receipt=render(self.spec,folder)
            self.assertFalse(receipt['visual_qa_complete'])
            self.assertEqual(receipt['expected_pages'],8)
            self.assertTrue((Path(folder)/'REPORT.pdf').read_bytes().startswith(b'%PDF'))
            md=(Path(folder)/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('Ограничения',md)
            self.assertEqual(json.loads((Path(folder)/'report_spec.json').read_text(encoding='utf-8')),self.spec)


if __name__ == '__main__': unittest.main()
