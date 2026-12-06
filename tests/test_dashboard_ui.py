import time
import unittest

from dashboard_ui import QueueEstimates, page


class DashboardTests(unittest.TestCase):
    def test_sparse_queue_rate_and_eta(self):
        now = time.time()
        item = dict(directory='queue', pid=1, started_at=now-12000,
                    heartbeat=now, elapsed_seconds=12000, completed=35,
                    total=41, unit='stages', phase='benchmark', state='running')
        estimates = QueueEstimates()
        first = estimates.enrich([dict(item)])[0]
        self.assertAlmostEqual(first['display_speed'], 35/12000)
        self.assertAlmostEqual(first['display_eta_seconds'], 6*12000/35)
        item.update(heartbeat=now+1, elapsed_seconds=12001)
        self.assertIsNotNone(estimates.enrich([item])[0]['display_eta_seconds'])
        item.update(state='completed')
        self.assertIsNone(estimates.enrich([item])[0]['display_speed'])

    def test_page(self):
        html = page()
        self.assertIn('GuitarTabs · Монитор процессов', html)
        self.assertNotIn('SynthTab Monitor', html)
        self.assertIn('displayRate(s)', html)
        self.assertIn("period='мин'", html)
        self.assertIn("period='ч'", html)
        self.assertIn('setInterval(refresh,1000)', html)
        self.assertLess(html.index('const kindNames='),html.index("Object.assign(kindNames,{dev_train:"))
        self.assertIn('Вся очередь:',html)
        self.assertIn('Train loss:',html)

    def test_guitarset_queue_is_bytes_not_equal_archives(self):
        import tempfile
        from pathlib import Path
        from audio_utils import atomic_json_save
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory=root/'monitors'/'guitarset_download'/'all'
            directory.mkdir(parents=True)
            atomic_json_save({'files':[{'key':'annotation.zip','size':40},{'key':'audio_mono-mic.zip','size':660}]},root/'guitarset'/'source.json')
            now=time.time()
            def item(path,kind,done,total,state='running',phase='download'):
                return dict(directory=str(path),kind=kind,pid=1,started_at=now-30,heartbeat=now,
                            elapsed_seconds=30,completed=done,total=total,state=state,unit='bytes',phase=phase)
            parent=item(directory,'guitarset_download',1,2);parent['unit']='stages'
            children=[item(directory/'annotation_zip','download',40,40,'completed'),item(directory/'audio_mono-mic_zip','download',66,660)]
            result=QueueEstimates().enrich([parent]+children)[0]
            self.assertEqual(result['unit'],'bytes')
            self.assertEqual(result['completed'],106)
            self.assertEqual(result['total'],700)
            self.assertAlmostEqual(result['progress_percent'],100*106/700)
