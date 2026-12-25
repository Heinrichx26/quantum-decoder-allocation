"""Check first-answer capacity and transfer a spacing chosen on an earlier shot window."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_link import HOME, SCALE, DEADLINE, serve
from feedback_stats import weights


HARDWARE = pd.read_csv(HOME/'hardware.csv').set_index('rounds')
ALLOWANCE = round(HARDWARE.loc[9,'overhead_max']*SCALE)
LIMIT = DEADLINE - ALLOWANCE
METHODS = ['single','weighted','compiled','direct','eight']


def capacity(ages, spacing):
    ordered = np.sort(np.where(ages<0, DEADLINE, ages), axis=1)
    offsets = spacing*np.arange(ages.shape[1])
    starts = np.maximum.accumulate(ordered-offsets,axis=1)+offsets
    return (starts<=LIMIT).sum(axis=1)


def spacing_limit(ages):
    ordered = np.sort(ages, axis=1)
    feasible = (ordered[:,0]>=0) & (ordered[:,-1]<=LIMIT)
    remaining = np.arange(ages.shape[1]-1,0,-1)
    bounds = ((LIMIT-ordered[:,:-1])//remaining).min(axis=1)
    return np.where(feasible,np.minimum(bounds,ALLOWANCE),-1)


def grid_answer(times,bits,spacing):
    # Each frame is independent. A first transmission uses the newest available value.
    n, streams, stages = times.shape
    assert stages==2 and spacing>0
    first = np.where(times[:,:,0]>=0,times[:,:,0],DEADLINE)
    changed = (times[:,:,1]>=0) & (bits[:,:,1]!=bits[:,:,0])
    second = np.where(changed,times[:,:,1],DEADLINE)
    answer = np.full((n,streams),-1,dtype=int)
    for offset in reversed(range(min(2*streams,1+LIMIT//spacing))):
        tick = LIMIT-spacing*offset
        waiting = answer<0
        update = np.where(answer!=bits[:,:,1],second,DEADLINE)
        available = np.where(waiting,first,update)
        priority = np.where(available<=tick, available+(~waiting)*DEADLINE, 3*DEADLINE)
        selected = np.argmin(priority,axis=1)
        rows = np.flatnonzero(priority.min(axis=1)<3*DEADLINE)
        index = rows,selected[rows]
        answer[index] = np.where(second[index]<=tick,bits[:,:,1][index],bits[:,:,0][index])
    return answer


def check():
    spacing = 2*SCALE
    ages = np.array(list(product([-1,0,SCALE,LIMIT-3*spacing,LIMIT-2*spacing,LIMIT-spacing,LIMIT,LIMIT+1],repeat=4)))
    feasible = np.zeros(len(ages),dtype=int)
    for order in permutations(range(4)):
        clock = np.zeros(len(ages),dtype=int)
        count = np.zeros(len(ages),dtype=int)
        for i in order:
            start = np.maximum(clock,ages[:,i])
            use = (ages[:,i]>=0) & (start<=LIMIT)
            clock = np.where(use,start+spacing,clock)
            count += use
        feasible = np.maximum(feasible,count)
    assert np.array_equal(feasible,capacity(ages,spacing))
    assert np.array_equal(feasible==4,spacing_limit(ages)>=spacing)
    print(len(ages),'first-answer patterns checked against all 24 orders')


def archive(folder,phase):
    source = HOME / (folder+'_'+phase)
    p = json.loads((source/'protocol.json').read_text())
    assert sha256((source/'streams.npz').read_bytes()).hexdigest()==p['trace_hash']
    assert p['workers']==2 and p['budget_us']==8 and p['period_us']==11 and p['scale']==SCALE
    assert len(p['jobs'])==len(set(map(tuple,p['jobs'])))==len(p['inputs'])
    with np.load(source/'streams.npz') as data:
        return p, {name:data[name] for name in data.files}


def pairs(p,records,collection,method):
    jobs = [name for c,name in p['jobs'] if c==collection]
    units = sorted({name.split('/')[0] for name in jobs})
    assert len(units)%2==0 and len(jobs)==2*len(units)
    for position in range(0,len(units),2):
        for repeat in (0,1):
            names = [f'{method}{collection}_{unit}_{basis}_{repeat}' for unit in units[position:position+2] for basis in ('X','Z')]
            data = np.stack([records[name] for name in names], axis=1)
            assert data.shape==(p['count'],4,5)
            times,bits = data[:,:,:2],data[:,:,2:4]
            assert np.isin(data[:,:,4],[0,1]).all() and np.isin(bits,[-1,0,1]).all()
            assert np.array_equal(times>=0,bits>=0)
            assert ((times[:,:,1]<0) | ((times[:,:,0]>=0) & (times[:,:,0]<=times[:,:,1]))).all()
            yield position//2,repeat,data


def evaluate(phase):
    smoke = phase=='smoke'
    if smoke:
        check()
    train, initial = archive('link',phase)
    test, traces = archive('link_confirm',phase)
    assert train['start']+train['count']<=test['start']
    assert train['binary_hash']==test['binary_hash']
    assert set(train['inputs'].values()).isdisjoint(test['inputs'].values())
    assert sorted(train['jobs'])==sorted(test['jobs'])
    assert set(test['methods'].values())==set(METHODS)
    if not smoke:
        assert (train['start'],test['start'],train['count'],test['count'])==(27500,37500,2500,2500)
        assert len(train['jobs'])==100
    limits = np.concatenate([spacing_limit(d[:,:,0]) for _,_,d in pairs(train,initial,1,'')])
    available = np.sort(limits[limits>=0])
    spacing = int(available[len(available)//100])
    assert spacing>0 and (available>=spacing).mean()>=.99
    settings = sorted(set([0,15*SCALE//10,2*SCALE,25*SCALE//10,spacing]))
    rows = []
    for collection in (1,2):
        expected = {}
        for method in METHODS:
            for pair,repeat,data in pairs(test,traces,collection,method+'_'):
                times,bits,truth = data[:,:,:2],data[:,:,2:4],data[:,:,4]
                assert np.array_equal(expected.setdefault(pair,truth.copy()),truth)
                limits_by_frame = spacing_limit(times[:,:,0])
                for gap in settings:
                    earlier = serve(times,bits,gap,5,LIMIT)[0]
                    later = serve(times,bits,gap,8,LIMIT)[0]
                    maximum = capacity(times[:,:,0],gap)
                    assert np.array_equal(maximum==4,limits_by_frame>=gap)
                    assert np.array_equal(maximum,(later>=0).sum(axis=1))
                    assert np.array_equal(later>=0,earlier>=0)
                    if gap:
                        assert np.array_equal(later,grid_answer(times,bits,gap))
                    else:
                        assert np.array_equal(earlier,later)
                    rescued = int(((earlier!=truth)&(later==truth)).sum())
                    reversed_bits = int(((earlier==truth)&(later!=truth)).sum())
                    rows.append(dict(collection=collection,pair=pair,repeat=repeat,method=method,spacing=gap/SCALE,
                                     requests=truth.size,frames=len(truth),eligible=(limits_by_frame>=0).sum(),
                                     complete=(maximum==4).sum(),immediate=(earlier!=truth).sum(),slots=(later!=truth).sum(),
                                     miss=(later<0).sum(),rescued=rescued,reversed_bits=reversed_bits,net=rescued-reversed_bits))
    frame = pd.DataFrame(rows)
    assert (frame.net==frame.immediate-frame.slots).all()
    assert not frame.duplicated(['collection','pair','repeat','method','spacing']).any()
    stored = pd.read_csv(HOME/('link_confirm_'+phase)/'summary.csv')
    keys = ['collection','method','spacing']
    totals = frame.groupby(keys).sum(numeric_only=True).drop(columns=['pair','repeat'])
    check_rows = stored.rename(columns={'service':'spacing'}).set_index(keys)
    for col in ('requests','immediate','slots','miss'):
        assert np.array_equal(totals.loc[check_rows.index,col],check_rows[col])
    stats = []
    paired_summary = []
    for collection,subset in frame.groupby('collection'):
        paired = subset.pivot_table(index='pair',columns=['method','spacing'],values='net',aggfunc='sum')
        assert len(paired)==(1 if smoke else {1:8,2:17}[collection])
        factor = 1000/totals.loc[collection].requests.iloc[0]
        samples = weights(len(paired),length=2,trials=100 if smoke else 20000)
        boot = samples@paired.to_numpy()*factor
        for j,(method,point) in enumerate(paired.columns):
            low,high = np.quantile(boot[:,j],[.025,.975])
            stats.append(dict(collection=collection,method=method,spacing=point,lower=low,upper=high,
                              gain=paired.iloc[:,j].sum()*factor, wins=(paired.iloc[:,j]>0).sum()))
        complete_by_pair = subset.groupby(['pair','method','spacing'])[['eligible','complete']].sum()
        for point in settings:
            selected = complete_by_pair.xs(point/SCALE,level='spacing')
            ready = selected.eligible.unstack('method')
            complete = selected.complete.unstack('method')
            assert ready.index.equals(paired.index) and (ready > 0).all().all()
            assert complete.columns.equals(ready.columns) and (complete <= ready).all().all()
            conditional = (samples @ complete.to_numpy()) / (samples @ ready.to_numpy())
            columns = paired.columns.get_level_values('spacing') == point/SCALE
            assert columns.sum() == len(METHODS)
            min_net = boot[:,columns].min(axis=1)
            low, high = np.quantile(min_net,[.025,.975])
            worst = conditional.min(axis=1)
            cov_low, cov_high = np.quantile(worst,[.025,.975])
            paired_summary.append(dict(collection=collection, spacing=point/SCALE,
                                       min_gain=paired.loc[:,columns].sum().min()*factor,
                                       gain_lower=low, gain_upper=high,
                                       min_conditional=(complete.sum()/ready.sum()).min(),
                                       coverage_lower=cov_low, coverage_upper=cov_high))
    summary = totals.join(pd.DataFrame(stats).set_index(keys)).reset_index()
    summary['conditional'] = summary.complete / summary.eligible
    summary['coverage'] = summary.complete / summary.frames
    folder = HOME / ('spacing_'+phase)
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder/'outcomes.csv',index=False)
    summary.to_csv(folder/'summary.csv',index=False)
    margins = pd.DataFrame(paired_summary)
    margins.to_csv(folder/'minimum.csv',index=False)
    print(margins.round(6).to_string(index=False))
    protocol = dict(training_collection=1,transfer_collection=2,training_method='weighted',quantile=.01,
                    training_frames=len(limits),eligible=len(available),complete=int((available>=spacing).sum()),
                    spacing=spacing/SCALE,allowance=ALLOWANCE/SCALE,seed=83405,replications=len(samples),block_pairs=2,
                    first_hash=train['trace_hash'],second_hash=test['trace_hash'],code=sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Spacing',spacing/SCALE,'training frames',len(limits),'eligible',len(available))
    print(summary[summary.spacing==spacing/SCALE][['collection','method','complete','eligible','conditional','coverage']].round(5).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    evaluate(parser.parse_args().phase)
