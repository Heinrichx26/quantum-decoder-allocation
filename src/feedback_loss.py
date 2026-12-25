"""Exact loss budgets for revision messages after a reliable first delivery."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_reservation import profiles
from feedback_resume import capacity, revisions


def weights(errors, depth):
    current = (depth >= 0) & ~errors[np.arange(len(depth)),depth]
    one = current & (depth > 0) & errors[np.arange(len(depth)),depth-1]
    two = current & (depth == 2) & ~errors[:,1] & errors[:,0]
    return one, two


def damage(single, double, drops):
    return min(single,drops) + min(double, max(0,drops-single)//2)


def validate():
    for size in range(1, 7):
        for bits in product((False,True),repeat=size):
            first_change = next((index for index, bit in enumerate(bits) if bit != bits[0]),size)
            retained = sum(1 << index for index in range(first_change,size))
            for send in range(0, 1 << size, 2):
                identical = all(bits[(alive | 1).bit_length()-1] == bits[((alive & send) | 1).bit_length()-1]
                                for alive in range(0,1 << size,2))
                assert identical == ((retained & send) == retained)
    versions = [(level, bits) for level in range(3) for bits in product((False,True),repeat=3)]
    for pair in product(versions, repeat=2):
        stages = np.array([entry[0] for entry in pair])
        errors = np.array([entry[1] for entry in pair])
        single, double = (int(flag.sum()) for flag in weights(errors, stages))
        maximum = np.zeros(5,dtype=int)
        for masks in product(range(4),repeat=2):
            loss = sum(mask.bit_count() for mask in masks)
            delta = 0
            for index, mask in enumerate(masks):
                stage = stages[index]
                while stage and mask & (1 << (stage-1)):
                    stage -= 1
                delta += int(errors[index,stage])-int(errors[index,stages[index]])
            maximum[loss:] = np.maximum(maximum[loss:],delta)
        assert all(damage(single,double,budget) == value for budget,value in enumerate(maximum))


def run(smoke):
    validate()
    rows = []
    folder = HOME / ('reservation_smoke' if smoke else 'reservation_series')
    for meta, times, classes, changed, errors in profiles(smoke):
        for budget in (11,22,63):
            first, slots = capacity(times,110,10*budget,2,0)
            depth = revisions(times,first,slots,110,10*budget,True,0,2)[0]
            single, double = weights(errors,depth)
            deliveries = np.maximum(0,depth).sum()
            first_change = (depth >= 1) & (errors[:,1] != errors[:,0])
            last_change = (depth == 2) & (errors[:,2] != errors[:,1])
            repeats = (depth == 2) & first_change & ~last_change
            changes = first_change.sum() + last_change.sum()
            retained = changes + repeats.sum()
            assert single.sum() + double.sum() <= changes <= retained <= deliveries
            assert (repeats & errors[:,0]).sum() == double.sum()
            current = (depth < 0) | errors[np.arange(len(depth)),depth]
            plain = (depth < 0) | errors[:,0]
            rows.append(dict(**meta, budget=budget, single=single.sum(), double=double.sum(),
                             updates=deliveries, changes=changes, retained=retained,
                             repeat_gain=(repeats & errors[:,0]).sum() - (repeats & ~errors[:,0]).sum(),
                             failures=current.sum(), plain=plain.sum()))
    frame = pd.DataFrame(rows)
    keys = ['collection','acquisition','basis','repeat','budget']
    for name, method, column in [('resume','resume','failures'),('paired','plain','plain')]:
        prior = pd.read_csv(folder/(name+'.csv'))
        match = prior[(prior.period == 11) & (prior.method == method)].set_index(keys)
        np.testing.assert_array_equal(frame[column], match.loc[frame.set_index(keys).index,'failures'])
    fields = ['requests','single','double','updates','changes','retained','repeat_gain','failures','plain']
    totals = frame.groupby(['collection','budget'])[fields].sum()
    totals['saved_percent'] = 100 * (1 - totals.retained / totals.updates)
    totals['gain'] = totals.plain - totals.failures
    totals['break_even'] = totals.gain + (totals.gain - totals.single).clip(lower=0)
    for record in totals.itertuples():
        assert record.gain > 0
        assert damage(record.single,record.double,record.break_even-1) == record.gain-1
        assert damage(record.single,record.double,record.break_even) == record.gain
    frame.to_csv(folder / 'erasure_profiles.csv',index=False)
    totals.to_csv(folder / 'erasure.csv')
    print(totals.to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    run(parser.parse_args().phase == 'smoke')
