from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_link import HOME, SCALE, LATENCY, DEADLINE, serve, weights


SERVICE = 2 * SCALE
GUARDED = round(pd.read_csv(HOME / 'hardware.csv').set_index('rounds').loc[9, 'overhead_max'] * SCALE)
LIMIT = DEADLINE - GUARDED


def clocks():
    import h5py
    from ankaa_data import acquire
    with h5py.File(acquire('fast_feedback_raw_data.h5'),'r') as source:
        records = source['circuit_7/result']
        counts = records['decoder_shot_results'][:,2:5].astype(np.int64).sum(axis=1)
        elapsed = records['time'][:].astype(np.int64) * 4 + 1580
        overhead = elapsed * 10000 - counts * 64000
    assert len(overhead) == 1000 and overhead.max() == GUARDED and overhead.mean() == LATENCY
    assert (overhead >= SERVICE).all()
    print(Counter(overhead))
    return pd.Series(overhead).value_counts().sort_index().rename_axis('ticks').reset_index(name='count')


def stream_data(folder, collection):
    meta = json.loads((folder / 'protocol.json').read_text())
    assert sha256((folder / 'streams.npz').read_bytes()).hexdigest() == meta['trace_hash']
    units = sorted({name.split('/')[0] for group,name in meta['jobs'] if group==collection})
    with np.load(folder / 'streams.npz') as archive:
        for offset in range(0, len(units), 2):
            for repeat in (0,1):
                data = np.stack([archive[f'{collection}_{unit}_{basis}_{repeat}'] for unit in units[offset:offset+2]
                                 for basis in ('X','Z')], axis=1)
                assert data.shape == (meta['count'],4,5)
                yield offset//2, repeat, data


def delay_loss(data, distribution):
    times, bits, truth = data[:,:,:2], data[:,:,2:4], data[:,:,4]
    result = {}
    for label, rule, allowance in [('immediate',5,GUARDED), ('slots',8,GUARDED), ('mean',8,LATENCY)]:
        log = np.full_like(times,-1)
        chosen, sent = serve(times,bits,SERVICE,rule,DEADLINE-allowance,log)[:2]
        assert (log>=0).sum() == sent
        assert ((log<0) | (log>=times)).all()
        delivery = np.zeros_like(log,dtype=float)
        for ticks, count in distribution.itertuples(index=False,name=None):
            delivery += ((log>=0) & (log+ticks<=DEADLINE)) * (count/1000)
        assert np.max(delivery) <= 1+1.e-12
        first, revised = delivery.transpose(2,0,1)
        missing = (1-first)*(1-revised)
        wrong = (bits[:,:,1]!=truth)*revised + (bits[:,:,0]!=truth)*first*(1-revised)
        if allowance == GUARDED:
            assert np.allclose(missing, chosen<0) and np.allclose(missing+wrong,chosen!=truth)
        result[label+'_miss'] = missing.sum()
        result[label+'_fail'] = (missing+wrong).sum()
    return result


def stagger(data, span):
    phase = (np.arange(4,dtype=np.int64)*span)//3
    origin = (np.arange(len(data))[:,None]*DEADLINE+phase).ravel()
    full = data.reshape(-1,5)
    truth = full[:,4]
    release = origin[:,None] + full[:,:2]
    expiry = origin + LIMIT
    selectable = (full[:,:2]>=0) & (release<=expiry[:,None])
    selectable[:,1] &= full[:,2] != full[:,3]
    sequence = np.flatnonzero(selectable.ravel())
    sequence = sequence[np.argsort(release.ravel()[sequence],kind='stable')]
    # Each deadline contributes its own progression, ending at that deadline.
    residues = np.unique(expiry % SERVICE)
    last_by_residue = [expiry[expiry % SERVICE == residue].max() for residue in residues]
    candidates = np.sort(np.concatenate([np.arange(end, -1, -SERVICE) for end in last_by_residue]))
    starts = []
    pending = set()
    serviced = set()
    clock = cursor = 0
    while cursor<len(sequence) or pending:
        if not pending:
            clock = max(clock, int(release.flat[sequence[cursor]]))
        while cursor<len(sequence) and release.flat[sequence[cursor]]<=clock:
            pending.add(int(sequence[cursor]//2))
            cursor += 1
        pending = {request for request in pending if clock<=expiry[request]}
        if not pending:
            continue
        request = min(pending, key=lambda index:(index in serviced,expiry[index],release[index,0],index))
        pending.remove(request)
        version = int(selectable[request,1] and release[request,1]<=clock)
        starts.append((request,version,clock))
        serviced.add(request)
        clock += SERVICE
    before = np.full(len(full),-1,dtype=int)
    after = before.copy()
    sent = 0
    if starts:
        order, versions, ticks = np.asarray(starts).T
        mapped = candidates[np.searchsorted(candidates,ticks)]
        assert np.all(mapped>=ticks) and np.all(mapped<=expiry[order]) and np.all(np.diff(mapped)>=SERVICE)
        assert np.all(ticks>=release[order,versions])
        latest = ((full[order,1]>=0) & (release[order,1]<=mapped)).astype(int)
        assert np.all(latest>=versions)
        np.maximum.at(before,order,versions)
        np.maximum.at(after,order,latest)
        sent = len(np.unique(2*order+latest))
        assert sent<=len(starts)
    assert np.array_equal(before<0,after<0) and np.all(after>=before)
    answers = np.where(before>=0,full[np.arange(len(full)),before+2],-1)
    revised = np.where(after>=0,full[np.arange(len(full)),after+2],-1)
    wrong_before,wrong_after = answers!=truth,revised!=truth
    return dict(miss=int((after<0).sum()), original=int(wrong_before.sum()), aligned=int(wrong_after.sum()),
                corrected=int((wrong_before & ~wrong_after).sum()), reversed=int((~wrong_before & wrong_after).sum()),
                packets=len(starts), aligned_packets=sent, newer=int((after>before).sum()))


def evaluate(phase, refresh):
    folder = HOME / ('link_'+phase)
    distribution = clocks() if refresh else pd.read_csv(folder / 'clock_histogram.csv')
    assert distribution['count'].sum()==1000 and distribution.ticks.max()==GUARDED
    assert (distribution.ticks * distribution['count']).sum()==1000*LATENCY
    if refresh:
        distribution.to_csv(folder / 'clock_histogram.csv',index=False)
    timing, rows = [], []
    for collection in (1,2):
        for pair,repeat,data in stream_data(folder,collection):
            meta = dict(collection=collection,pair=pair,repeat=repeat,requests=data.shape[0]*4)
            timing.append(dict(**meta,**delay_loss(data,distribution)))
            for span in (0,3*SCALE,6*SCALE,3*DEADLINE//4):
                state = stagger(data,span)
                assert state['corrected']-state['reversed']==state['original']-state['aligned']
                rows.append(dict(**meta,step=span/(3*SCALE),**state))
    clocks_table = pd.DataFrame(timing)
    data = pd.DataFrame(rows)
    data['net'] = data.original-data.aligned
    profile = pd.read_csv(folder/'sensitivity.csv').query('experiment=="guard" and service==2 and allowance==3.0504')
    totals = clocks_table.groupby('collection').sum(numeric_only=True)
    assert np.allclose(profile.saved, totals.immediate_fail - totals.slots_fail)
    assert np.allclose(profile.miss, totals.slots_miss)
    assert np.allclose(totals.mean_miss,profile.miss+(profile.unguarded_miss-profile.miss)*distribution.loc[distribution.ticks>LATENCY,'count'].sum()/1000)
    records = []
    for (collection,step),group in data.groupby(['collection','step']):
        sums = group.drop(columns=['collection','pair','repeat','step']).sum()
        pairs = group.groupby('pair').net.sum()
        draws = weights(len(pairs),length=2,trials=100 if phase=='smoke' else 20000)
        lower,upper = np.quantile((draws@pairs.to_numpy())*1000/sums.requests,[.025,.975])
        records.append(dict(collection=collection,step=step,**sums.to_dict(),gain=1000*sums.net/sums.requests,
                            lower=lower,upper=upper,wins=(pairs>0).sum()))
    summary = pd.DataFrame(records)
    print(totals.round(2).to_string())
    print(summary.round(4).to_string(index=False))
    clocks_table.to_csv(folder / 'clock_replay.csv',index=False)
    data.to_csv(folder/'stagger_pairs.csv',index=False)
    summary.to_csv(folder/'stagger.csv',index=False)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    evaluate(args.phase,args.refresh)
