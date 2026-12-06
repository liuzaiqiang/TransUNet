import unittest
from copy import deepcopy
from medical.test_report import METRIC_KEYS, log_test_report, attach_confusion_totals


class TestEvaluationReport(unittest.TestCase):
    def test_report_counts_values_and_no_mutation(self):
        for count, names in [(12, ('aorta', 'gallbladder', 'left kidney', 'right kidney', 'liver', 'pancreas', 'spleen', 'stomach')),
                             (40, ('RV', 'MYO', 'LV'))]:
            cases = ['case{:04d}'.format(i) for i in range(count)]
            rows = [dict({k: 0.75 for k in METRIC_KEYS}, case=case, class_id=i, organ=organ, empty='none')
                    for case in cases for i, organ in enumerate(names, 1)]
            rows[0]['hd95'] = None
            rows[0]['empty'] = 'one'
            def aggregate(items):
                r = {'n': len(items)}
                for key in METRIC_KEYS:
                    values = [x[key] for x in items if x[key] is not None]
                    r[key] = sum(values) / len(values) if values else None
                    r[key + '_n'] = len(values)
                return r
            result = aggregate(rows)
            result.update(phase='test', distance_unit='voxel_grid',
                          by_case={c: aggregate([r for r in rows if r['case'] == c]) for c in cases},
                          by_organ={n: aggregate([r for r in rows if r['organ'] == n]) for n in names})
            for row in rows:
                row.update(tp=3, tn=10, fp=2, fn=1)
            attach_confusion_totals(result, rows)
            self.assertEqual(result['tp'], 3 * len(rows))
            self.assertEqual(result['by_case'][cases[0]]['tn'], 10 * len(names))
            self.assertEqual(result['by_organ'][names[0]]['fn'], count)
            original = deepcopy((result, rows))
            with self.assertLogs(level='INFO') as captured:
                log_test_report(result, rows)
            lines = captured.output
            self.assertEqual(sum('CASE_MEAN case=' in x for x in lines), count)
            self.assertEqual(sum('CASE_ORGAN case=' in x for x in lines), count * len(names))
            self.assertEqual(sum('ORGAN_MEAN organ=' in x for x in lines), len(names))
            self.assertEqual(sum('OVERALL_MEAN ' in x for x in lines), 1)
            self.assertTrue(any('hd95=NA' in x and 'empty=one' in x for x in lines))
            self.assertTrue(any('dice=0.750000' in x for x in lines))
            self.assertTrue(any('hd95=0.750000({}/{})'.format(len(rows)-1, len(rows)) in x and 'OVERALL_MEAN' in x for x in lines))
            self.assertTrue(any('CASE_ORGAN case=' in x and 'TP=3 TN=10 FP=2 FN=1' in x for x in lines))
            self.assertEqual((result, rows), original)


if __name__ == '__main__':
    unittest.main()
