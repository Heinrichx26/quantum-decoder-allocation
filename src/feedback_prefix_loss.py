"""Minimal per-prefix publication with an unprotected first response."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from feedback_policy import HOME


def necessary(bits, budget):
    mask = 0
    position = 0
    for index, value in enumerate(bits):
        position = position + 1 if index > 0 and bits[index-1] == value else 1
        if position <= budget + 1:
            mask |= 1 << index
    return mask


def validate():
    for length in range(1,7):
        for bits in product((0,1), repeat=length):
            for budget in range(length+1):
                required = necessary(bits,budget)
                for send in range(1 << length):
                    valid = True
                    for erased in range(1 << length):
                        if erased.bit_count() > budget:
                            continue
                        full = retained = None
                        for index, value in enumerate(bits):
                            if not (erased >> index) & 1:
                                full = value
                                if (send >> index) & 1:
                                    retained = value
                            if full != retained:
                                valid = False
                                break
                        if not valid:
                            break
                    assert valid == ((required & send) == required)


def run(smoke):
    validate()
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    paths = sorted((HOME.parent / 'capacity' / 'series' / 'workers2').glob('sample*.npz'))
    target = folder / 'histories.csv'
    if paths:
        assert len(paths) == 32
        rows = []
        for path in paths[:2] if smoke else paths:
            with np.load(path,allow_pickle=False) as archive:
                logs = archive['trace'][archive['order']==2]
            for repeat, trace in enumerate(logs):
                bits = trace[:,8:11].astype(np.int64)
                for budget in (11,22,33,46,63,80):
                    eligible = (trace[:,5:8]>=0) & (trace[:,5:8]<=budget)
                    assert (np.diff(eligible.astype(int),axis=1)<=0).all()
                    length = eligible.sum(axis=1)
                    code = (1 << length) + ((bits*eligible) @ np.array([1,2,4]))
                    for pattern, count in enumerate(np.bincount(code,minlength=16)):
                        if count:
                            rows.append(dict(profile=path.stem,repeat=repeat,budget=budget,
                                             pattern=pattern,count=count))
        frame = pd.DataFrame(rows)
        frame.to_csv(target,index=False)
    else:
        frame = pd.read_csv(target)
    prior = pd.read_csv(folder/'receipt_profiles.csv').set_index(['profile','repeat','budget'])
    output = []
    for keys, group in frame.groupby(['profile','repeat','budget']):
        record = prior.loc[keys]
        assert group['count'].sum()==record.requests
        all_messages = reliable = zero = one = two = vulnerable = 0
        for row in group.itertuples():
            count = row.pattern.bit_length()-1
            bits = [(row.pattern >> index)&1 for index in range(count)]
            if count == 0:
                continue
            first_change = next((index for index, value in enumerate(bits) if value != bits[0]), count)
            reliable += row.count*(count+1-first_change)
            all_messages += row.count*count
            zero += row.count*necessary(bits,0).bit_count()
            one += row.count*necessary(bits,1).bit_count()
            two += row.count*necessary(bits,2).bit_count()
            vulnerable += row.count*int(count>=2 and first_change==count)
        live = record.requests-record.missing
        assert all_messages==live+record.updates==two
        assert reliable==live+record.kept and zero==live+record.changes
        assert zero<=reliable<=one<=two
        output.append(dict(profile=keys[0],repeat=keys[1],budget=keys[2],all_messages=two,
                           reliable=reliable,zero=zero,one=one,vulnerable=vulnerable))
    totals = pd.DataFrame(output).groupby('budget').sum(numeric_only=True).drop(columns='repeat')
    totals['saving_pct'] = 100*(1-totals.one/totals.all_messages)
    totals.to_csv(folder/'unprotected.csv')
    print(totals.round(3).to_string())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    run(parser.parse_args().phase=='smoke')
