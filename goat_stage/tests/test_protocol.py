import unittest
from goat_stage.training.protocol import select_best,paired_bootstrap


class ProtocolTests(unittest.TestCase):
    def test_shorter_window_wins_quality_tie(self):
        items=[dict(id='long',score=.8,window=257,cost_seconds=10),dict(id='short',score=.799,window=33,cost_seconds=20)]
        self.assertEqual(select_best(items)['id'],'short')

    def test_cost_only_breaks_same_window_tie(self):
        items=[dict(id='a',score=.8,window=65,cost_seconds=10),dict(id='b',score=.799,window=65,cost_seconds=9)]
        self.assertEqual(select_best(items)['id'],'b')

    def test_exact_decimal_tie_boundary(self):
        items=[dict(id='long',score=.8,window=257,cost_seconds=1),dict(id='short',score=.798,window=33,cost_seconds=2)]
        self.assertEqual(select_best(items)['id'],'short')

    def test_beyond_tolerance_keeps_quality(self):
        items=[dict(id='long',score=.8,window=257,cost_seconds=10),dict(id='short',score=.797,window=33,cost_seconds=1)]
        self.assertEqual(select_best(items)['id'],'long')

    def test_paired_bootstrap_by_groups_not_amp_versions(self):
        model={'item0':dict(group='g0',active_f1=.5),'item1':dict(group='g0',active_f1=.7),'item2':dict(group='g1',active_f1=.9)}
        report=paired_bootstrap({'a':model,'b':model})
        self.assertEqual(report['independent_groups'],2)
        self.assertEqual(report['pairs'][0]['percentile_95_interval'],[0.,0.])
        self.assertEqual(report,paired_bootstrap({'a':model,'b':model}))

    def test_missing_comparison_item_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            paired_bootstrap({'a':{'item':dict(group='g',active_f1=.5)},'b':{}})


if __name__=='__main__': unittest.main()
