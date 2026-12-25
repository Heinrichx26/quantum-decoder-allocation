from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from feedback_stats import HOME, weights


SCALE = 10_000_000
DEADLINE = 11 * SCALE
LATENCY = 30_340_032
CUTOFF = DEADLINE - LATENCY
SERVICES = (0, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 15_000_000,
            20_000_000, 25_000_000, LATENCY)
RULES = ('fifo', 'expiry', 'merge', 'priority', 'reserve', 'delta', 'first', 'changed', 'slots')
SEED = 64127


def capture(phase, folder, confirm=False):
    from feedback_walk_run import inputs, policies
    from series_data import location, cases
    from feedback_other import groups
    if (Path(__file__).parent / 'communication').exists():
        from communication.feedback_weighted_run import run_batch, BINARY
    else:
        from feedback_weighted_run import run_batch, BINARY
    count, start = (250, 12000) if phase == 'smoke' else (2500, 27500)
    if confirm:
        start = 13500 if phase == 'smoke' else 37500
    methods = {33: 'adaptive', 51: 'single', 57: 'weighted', 62: 'compiled'}
    if confirm:
        methods = {51: 'single', 57: 'weighted', 62: 'compiled', 63: 'direct', 65: 'eight'}
    tables = policies(8, 2)
    jobs = [(collection, name) for collection, names in [(1, cases('series')), (2, groups('series'))]
            for name in (names[:4] if phase == 'smoke' else names)]
    seed = SEED + int(confirm)
    rng = np.random.default_rng(seed)
    rng.shuffle(jobs)
    protocol = dict(count=count, start=start, methods=methods, period_us=11, workers=2, budget_us=8,
                    scale=SCALE, latency_ticks=LATENCY, service_ticks=SERVICES, random_seed=seed,
                    jobs=jobs, binary_hash=sha256(BINARY.read_bytes()).hexdigest(), inputs={})
    assert round(pd.read_csv(HOME/'hardware.csv').set_index('rounds').loc[9,'overhead_mean']*SCALE) == LATENCY
    traces, totals = {}, []
    for index, (collection, name) in enumerate(jobs, 1):
        batch = inputs(collection, name, start, count)
        prior = name if collection == 1 else 'sample_00/' + name.split('/', 1)[1]
        with np.load(location(prior)) as model_data:
            model = model_data['base_dem'].tobytes()
        unit, _, basis, _ = name.split('/')
        key = f'{collection}_{unit}_{basis}'
        protocol['inputs'][key] = sha256(batch[3].tobytes()+batch[4].tobytes()+model).hexdigest()
        first = rng.permutation(list(methods))
        order = np.ascontiguousarray(np.r_[first, first[::-1]], dtype=np.int32)
        records = []
        for row in run_batch(batch, model, methods, order, 8, 2, tables, phase == 'smoke', collect=records):
            mode, trace = records[-1]
            times = np.rint(trace[:, 9:12]*SCALE).astype(np.int64)
            bits = trace[:, 12:15].astype(np.int64)
            assert methods[mode] == row['method']
            timely = (times >= 0) & (times <= CUTOFF)
            chosen = np.full(count,-1)
            for stage in range(3):
                chosen = np.where(timely[:,stage], bits[:,stage], chosen)
            assert np.array_equal(timely,(trace[:,9:12]>=0) & (trace[:,9:12]+LATENCY/SCALE<=11))
            missing = int((chosen < 0).sum())
            failures = int((chosen != batch[4]).sum())
            totals.append(dict(collection=collection, unit=unit, basis=basis, method=row['method'],
                               repeat=row['repeat'], position=row['position'], shots=count, failed=failures,
                               wrong=failures-missing, miss=missing, busy_us=row['busy_us']))
            if mode == 57 or confirm:
                assert (trace[:,11]<0).all()
                prefix = methods[mode] + '_' if confirm else ''
                traces[prefix+key+'_'+str(row['repeat'])] = np.column_stack([times[:,:2],bits[:,:2],batch[4]]).astype(np.int64)
        if index%10 == 0 or index==len(jobs):
            print('Captured',index,'of',len(jobs), flush=True)
    np.savez_compressed(folder/'streams.npz', **traces)
    pd.DataFrame(totals).to_csv(folder/'timed.csv',index=False)
    protocol['trace_hash'] = sha256((folder/'streams.npz').read_bytes()).hexdigest()
    (folder/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')


@njit
def serve(times, bits, service, rule, cutoff, log=None):
    periods, streams = times.shape[:2]
    slots = streams*2
    priorities = np.empty(slots, dtype=np.int64)
    answer = np.full((periods, streams), -1, dtype=np.int64)
    sent, peak, changed, defended = 0, 0, 0, 0
    for period in range(periods):
        for packet in range(slots):
            index, stage = packet//2, packet%2
            stamp = times[period,index,stage]
            if (stamp < 0 or stamp > cutoff or (stage and rule == 6)
                    or (stage and rule in (5,7,8) and bits[period,index,0] == bits[period,index,1])):
                stamp = cutoff+1
            priorities[packet] = stamp
        now, uncovered = 0, streams
        if rule == 8 and service > 0:
            now = cutoff - min(slots - 1, cutoff//service)*service
        while now <= cutoff:
            pending, best, rank, upcoming = 0, -1, 4*DEADLINE, cutoff+1
            for packet in range(slots):
                stamp = priorities[packet]
                if stamp > now:
                    upcoming = min(upcoming, stamp)
                    continue
                pending += 1
                index = packet//2
                key = stamp
                if rule >= 3 and answer[period,index] >= 0:
                    key += DEADLINE
                if key < rank:
                    best, rank = packet, key
            peak = max(peak, pending)
            if best < 0:
                if rule == 8 and service > 0:
                    now += service
                else:
                    now = upcoming
                continue
            index, stage = best//2, best%2
            seen = answer[period,index] >= 0
            if rule in (4,5) and seen and now < cutoff and now+uncovered*service > cutoff:
                defended += 1
                now = min(cutoff, upcoming)
                continue
            if rule >= 2 and not stage and priorities[best+1] <= now:
                priorities[best+1] = cutoff+1
                stage = 1
            if not seen:
                uncovered -= 1
            elif bits[period,index,stage] != answer[period,index]:
                changed += 1
            answer[period,index] = bits[period,index,stage]
            if log is not None:
                log[period, index, stage] = now
            sent += 1
            priorities[best] = cutoff+1
            now += service
    return answer, sent, peak, changed, defended


def fifo(times, bits, service):
    periods, streams = times.shape[:2]
    flat = (times + np.arange(periods)[:,None,None]*DEADLINE).ravel()
    packets = np.flatnonzero(times.ravel() >= 0)
    sequence = packets[np.argsort(flat[packets], kind='stable')]
    offsets = service*np.arange(len(sequence))
    starts = np.maximum.accumulate(flat[sequence] - offsets) + offsets
    peak = int((np.arange(1,len(sequence)+1) - np.searchsorted(starts, flat[sequence], side='left')).max(initial=0))
    timely = sequence[starts + LATENCY <= (sequence//(2*streams)+1)*DEADLINE]
    delivered = np.zeros(times.shape,dtype=bool)
    delivered.ravel()[timely] = True
    first, last = delivered[:,:,0], delivered[:,:,1]
    answer = np.where(last,bits[:,:,1], np.where(first,bits[:,:,0], -1))
    return answer,len(sequence),peak,int((last & (bits[:,:,0]!=bits[:,:,1])).sum()),0


def capacity(ages, service):
    earliest = np.sort(np.where(ages<0,DEADLINE,ages),axis=1)
    offset = np.arange(ages.shape[1])*service
    return (np.maximum.accumulate(earliest-offset,axis=1)+offset <= CUTOFF).sum(axis=1)


def bounds(data, service):
    matches = data[:,:,2:4] == data[:,:,4:5]
    earliest = np.where(matches,data[:,:,:2],DEADLINE).min(axis=2)
    return capacity(data[:,:,0],service),capacity(earliest,service)


def brute(row, service):
    limit, correct = 0, 0
    packets = [(index,stage) for index,record in enumerate(row) for stage in (0,1) if record[stage]>=0]
    for length in range(1,len(packets)+1):
        for sequence in permutations(packets,length):
            delivered, now = {}, 0
            for index,stage in sequence:
                now = max(now,row[index,stage])
                if now > CUTOFF:
                    break
                delivered[index] = max(stage, delivered.get(index,-1))
                now += service
            limit = max(limit,len(delivered))
            correct = max(correct,sum(row[index,stage+2]==row[index,4] for index,stage in delivered.items()))
    return limit,correct


def simulate(data, phase):
    times, bits, truth = data[:,:,:2], data[:,:,2:4], data[:,:,4]
    for service in SERVICES:
        covered, optimal = bounds(data,service)
        if data.shape[1]==2 and phase=='smoke':
            assert np.array_equal(np.column_stack([covered,optimal]), [brute(row,service) for row in data])
        for rule, name in enumerate(RULES):
            chosen,sent,peak,changes,waits = (fifo(times,bits,service) if rule==0 else serve(times,bits,service,rule,CUTOFF))
            hits = (chosen==truth).sum(axis=1)
            served = (chosen>=0).sum(axis=1)
            assert (hits<=optimal).all() and (served<=covered).all()
            if rule in (4,5,6,8):
                assert np.array_equal(served,covered)
            if rule==0:
                baseline = chosen
            if service==0 and rule!=6:
                assert np.array_equal(chosen,baseline)
            miss = int(chosen.size-served.sum())
            failed = int(chosen.size-hits.sum())
            yield dict(service=service/SCALE,rule=name,shots=chosen.size,miss=miss,wrong=failed-miss,failed=failed,
                       optimum_miss=chosen.size-covered.sum(),optimum_fail=chosen.size-optimal.sum(),sent=sent,
                       busy_us=sent*service/SCALE,peak=peak,changes=changes,waits=waits,
                       rescue=((baseline!=truth)&(chosen==truth)).sum(),harm=((baseline==truth)&(chosen!=truth)).sum())


def replay(phase,folder):
    protocol = json.loads((folder/'protocol.json').read_text())
    assert protocol['trace_hash']==sha256((folder/'streams.npz').read_bytes()).hexdigest()
    with np.load(folder/'streams.npz') as source:
        traces = {key:source[key] for key in source.files}
    rows = []
    for collection in (1,2):
        units = sorted({name.split('/')[0] for group,name in protocol['jobs'] if group==collection})
        for width in (1,2):
            for position in range(0,len(units),width):
                selected = units[position:position+width]
                for repeat in (0,1):
                    data = np.stack([traces[f'{collection}_{unit}_{basis}_{repeat}'] for unit in selected
                                     for basis in ('X','Z')],axis=1)
                    for item in simulate(data,phase):
                        rows.append(dict(collection=collection,unit=selected[0],streams=2*width,repeat=repeat,**item))
    outcomes = pd.DataFrame(rows)
    timed = pd.read_csv(folder/'timed.csv')
    for collection in (1,2):
        reference = timed[(timed.collection==collection)&(timed.method=='weighted')].failed.sum()
        assert outcomes.query('collection==@collection and service==0 and rule=="fifo"').groupby('streams').failed.sum().eq(reference).all()
    outcomes.to_csv(folder/'outcomes.csv',index=False)


def report(phase,folder):
    frame = pd.read_csv(folder/'outcomes.csv')
    assert (frame.failed == frame.wrong + frame.miss).all()
    keys = ['collection','streams','service','rule']
    totals = frame.groupby(keys)[['shots','wrong','miss','failed','optimum_miss','optimum_fail','sent','busy_us','changes','waits','rescue','harm']].sum()
    totals['peak'] = frame.groupby(keys).peak.max()
    totals.to_csv(folder/'summary.csv')
    stats = []
    for (collection, streams), block in frame.groupby(keys[:2]):
        draws = weights(block.unit.nunique(),length=8//streams,trials=100 if phase=='smoke' else 20000)
        for service, group in block.groupby('service'):
            for cost in (.5,1.):
                loss = group.assign(loss=group.wrong+cost*group.miss).pivot_table(index='unit',columns='rule',values='loss',aggfunc='sum')
                scale = 1000/group.query('rule=="delta"').shots.sum()
                for proposed in ('delta','slots'):
                    for comparator in RULES:
                        gain = (loss[comparator]-loss[proposed]).to_numpy()*scale
                        interval = np.quantile(draws@gain,[.025,.975])
                        stats.append(dict(collection=collection,streams=streams,service=service,cost=cost,
                                          proposed=proposed,comparator=comparator,gain=gain.sum(),
                                          lower=interval[0],upper=interval[1],units=len(gain),wins=(gain>0).sum()))
    pd.DataFrame(stats).to_csv(folder/'contrasts.csv',index=False)
    print(totals.failed.unstack().to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--summary', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    destination = HOME / ('link_'+args.phase)
    destination.mkdir(exist_ok=True,parents=True)
    if not args.offline and not args.summary:
        capture(args.phase,destination)
    if not args.summary:
        replay(args.phase,destination)
    report(args.phase,destination)
