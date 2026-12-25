from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['shots', 'unresolved', 'valid_reference', 'valid_proposed', 'reference',
          'proposed', 'repairs', 'reversals']


def bound(records):
    totals = records.groupby('method')[FIELDS].sum()
    totals['gain'] = totals.reference - totals.proposed
    totals['resolved_gain'] = totals.valid_reference - totals.valid_proposed
    totals['lower'] = totals.valid_reference - totals.proposed
    totals['upper'] = totals.lower + totals.unresolved
    if not totals.gain.between(totals.lower, totals.upper).all():
        raise ValueError('Recorded gains exceed completion bounds')
    return totals.reset_index()


def summarize(phase):
    folder = ROOT / 'results' / 'feedback' / ('weighted_' + phase)
    source = folder / 'peer_checks.csv'
    data = pd.read_csv(source)
    reference_set = {'forest', 'gari', 'lsd', 'relay', 'hamld', 'corr', 'harmony', 'libra'}
    if data.duplicated(['group', 'method']).any() or not data.groupby('group').method.apply(set).eq(reference_set).all():
        raise ValueError('Decoder or group mismatch')
    if data[FIELDS].isna().any().any() or (data[FIELDS] < 0).any().any():
        raise ValueError('Missing or negative count')
    if not (data.reference - data.proposed == data.repairs - data.reversals).all():
        raise ValueError('Paired counts disagree')
    for field in ('reference', 'proposed'):
        valid = data['valid_' + field]
        if not (valid <= data.shots - data.unresolved).all() or not (data[field] - valid).between(0, data.unresolved).all():
            raise ValueError('Invalid fallback partition')
    common = data.loc[data.method != 'hamld']
    if common.groupby('group')[['shots', 'proposed']].nunique().ne(1).any().any():
        raise ValueError('Inconsistent common sample')
    totals = bound(data)
    print(totals[['method', 'shots', 'unresolved', 'gain', 'resolved_gain', 'lower', 'upper']].to_string(index=False))
    if phase == 'series':
        expected = data.distance.map({3: 500, 5: 150, 7: 64}).where(data.method == 'hamld', 2000)
        if data.group.nunique() != 28 or not data.shots.eq(expected).all():
            raise ValueError('Unexpected paired sample size')
        rows = [totals.assign(distance='all')]
        for distance, block in data.groupby('distance'):
            rows.append(bound(block).assign(distance=distance))
        target = folder / 'fallback_bounds.csv'
        pd.concat(rows, ignore_index=True).to_csv(target, index=False)
        paths = [source, target, folder / 'outcomes.csv', folder / 'order_sensitivity.csv',
                 ROOT / 'src' / 'feedback_order_sensitivity.py', ROOT / 'src' / 'feedback_stats.py',
                 ROOT / 'src' / 'feedback_weighted_stats.py', Path(__file__)]
        checksums = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
        (folder / 'sensitivity_checksums.json').write_text(json.dumps(checksums, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    summarize(parser.parse_args().phase)
