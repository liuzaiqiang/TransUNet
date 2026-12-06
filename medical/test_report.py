"""Readable standalone evaluation log from already computed metric records."""
import logging


METRIC_KEYS = ('dice', 'hd95', 'iou', 'assd', 'precision', 'recall', 'specificity', 'mae')


def _values(record, counts=False):
    cells = []
    for key in METRIC_KEYS:
        value = record.get(key)
        cell = 'NA' if value is None else '{:.6f}'.format(value)
        if counts:
            cell += '({}/{})'.format(record[key + '_n'], record['n'])
        cells.append(cell)
    return ' '.join('{}={}'.format(key, cell) for key, cell in zip(METRIC_KEYS, cells))


def log_test_report(result, rows):
    """Log all cases, case-organ records, organ summaries and existing overall means."""
    by_case, by_organ = result['by_case'], result['by_organ']
    logging.info('========== TEST METRICS REPORT phase=%s cases=%d organs=%d records=%d ==========',
                 result['phase'], len(by_case), len(by_organ), len(rows))
    logging.info('Dice/IoU/precision/recall/specificity/MAE are fractions; HD95/ASSD unit=%s; NA=undefined; (valid/total) follows each aggregate.',
                 result['distance_unit'])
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
