"""Readable standalone evaluation log from already computed metric records."""
import logging


METRIC_KEYS = ('dice', 'hd95', 'iou', 'assd', 'precision', 'recall', 'specificity', 'mae')


CONFUSION_KEYS = ('tp', 'tn', 'fp', 'fn')


def attach_confusion_totals(result, rows):
    # Sum integer one-vs-rest counts, not macro averages or cropped surface masks.
    def totals(items):
        return {k: sum(int(row[k]) for row in items) for k in CONFUSION_KEYS}
    result.update(totals(rows))
    for case, record in result['by_case'].items():
        record.update(totals([row for row in rows if row['case'] == case]))
    for organ, record in result['by_organ'].items():
        record.update(totals([row for row in rows if row['organ'] == organ]))
    result['confusion_count_policy'] = 'full-grid integer one-vs-rest sums; case/overall sums repeat negatives across classes'


def _values(record, counts=False):
    cells = []
    for key in METRIC_KEYS:
        value = record.get(key)
        cell = 'NA' if value is None else '{:.6f}'.format(value)
        if counts:
            cell += '({}/{})'.format(record[key + '_n'], record['n'])
        cells.append(cell)
    values = ' '.join('{}={}'.format(key, cell) for key, cell in zip(METRIC_KEYS, cells))
    return values + ''.join(' {}={}'.format(k.upper(), record[k]) for k in CONFUSION_KEYS if k in record)


def log_test_report(result, rows):
    """Log all cases, case-organ records, organ summaries and existing overall means."""
    by_case, by_organ = result['by_case'], result['by_organ']
    logging.info('========== TEST METRICS REPORT phase=%s cases=%d organs=%d records=%d ==========',
                 result['phase'], len(by_case), len(by_organ), len(rows))
    logging.info('Dice/IoU/precision/recall/specificity/MAE are fractions; HD95/ASSD unit=%s; NA=undefined; (valid/total) follows each aggregate.',
                 result['distance_unit'])
    logging.info('TP/TN/FP/FN are integer full-grid one-vs-rest counts; aggregate counts are sums, not means.')
    logging.info('========== PART 1: PER CASE MEAN ==========')
    for case, record in by_case.items():
        logging.info('CASE_MEAN case=%s %s', case, _values(record, counts=True))
    logging.info('========== PART 2: PER CASE PER ORGAN ==========')
    for record in rows:
        logging.info('CASE_ORGAN case=%s class_id=%d organ=%s %s empty=%s',
                     record['case'], record['class_id'], record['organ'], _values(record), record['empty'])
    logging.info('========== PART 3: PER ORGAN MEAN ==========')
    for organ, record in by_organ.items():
        logging.info('ORGAN_MEAN organ=%s %s', organ, _values(record, counts=True))
    logging.info('========== PART 4: OVERALL MEAN ==========')
    logging.info('OVERALL_MEAN %s', _values(result, counts=True))
    logging.info('========== END TEST METRICS REPORT ==========')
