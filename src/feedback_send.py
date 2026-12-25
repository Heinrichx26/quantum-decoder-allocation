"""Time three publication rules on identical, complete three-pass calculations."""
from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import platform
import zlib

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_stats import weights


def timing(smoke, folder):
    from series_run import prepare, location, cases, DISPATCH, PERIOD
    binary = Path(__file__).parent / 'vendor' / 'feedback_send.dll'
    library = ctypes.CDLL(str(binary)).capacity
    library.argtypes = DISPATCH.argtypes
    groups = cases('smoke' if smoke else 'series')
    np.random.default_rng(512419).shuffle(groups)
    count = 1000 if smoke else 10000
    records = []
    for group in groups:
        unit, patch, basis, length = group.split('/')
        with np.load(location(group)) as data:
            size, arrays, owners = prepare(data)
            raw = np.ascontiguousarray(data['detection_events'][10000-64:10000+count])
            truth = data['truth'][10000:10000+count]
        rng = np.random.default_rng(445241+zlib.crc32(group.encode()))
        modes = rng.permutation(3)
        forward = np.concatenate([np.roll(modes,offset) for offset in range(3)])
        order = np.ascontiguousarray(np.r_[forward,forward[::-1]],dtype=np.int32)
        trace = np.full((len(order),count,16),-1.,dtype=np.float64)
        status = library(*size,count,raw.shape[1],2,len(order),PERIOD,
                         *[item.ctypes.data for item in [*arrays,raw,order,trace]])
        assert status == 0 and len(owners)==2
        reference = trace[order==0, :, 12:15]
        assert (reference==reference[0]).all()
        bits = reference[0]
        assert np.isin(bits,[0,1]).all()
        changed = np.diff(bits,axis=1)!=0
        for index, part in enumerate(trace):
            mode = order[index]
            expected = np.ones_like(bits,dtype=bool)
            if mode == 1:
                expected[:,1:] = changed
            if mode == 2:
                expected[:,1:] = np.logical_or.accumulate(changed,axis=1)
            received = part[:,9:12]
            np.testing.assert_array_equal(received>=0, expected)
            np.testing.assert_array_equal(part[:,12:15],np.where(expected,bits,-1))
            assert (received[expected]>=part[:,5:8][expected]).all()
            reconstructed = np.where(expected[:,2],bits[:,2],np.where(expected[:,1],bits[:,1],bits[:,0]))
            np.testing.assert_array_equal(reconstructed,bits[:,2])
            for budget in [11,22,63]:
                valid = expected & (received <= budget)
                timely = valid[:,0]
                choice = np.where(valid[:,2],2,np.where(valid[:,1],1,0))
                wrong = timely & (bits[np.arange(count),choice]!=truth)
                records.append(dict(acquisition=unit,basis=basis,repeat=index//3,position=index,
                                    mode=['all','change','retain'][mode],budget=budget,requests=count,
                                    revisions=expected[:,1:].sum(),missing=(~timely).sum(),wrong=wrong.sum(),
                                    failures=(wrong|~timely).sum(),busy=(part[:,1]-part[:,0]).sum(),
                                    first_p99=np.quantile(received[:,0],.99),first_sum=received[:,0].sum()))
    frame = pd.DataFrame(records)
    frame.to_csv(folder / 'send.csv',index=False)
    manifest = dict(platform=platform.platform(),processor=platform.processor(),period=PERIOD,
                    binary_sha256=sha256(binary.read_bytes()).hexdigest(),shots=[10001,10000+count],
                    workers=2,order=groups)
    (folder/'send_protocol.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')


def summarize(smoke, folder):
    frame = pd.read_csv(folder / 'send.csv')
    assert len(frame)==(108 if smoke else 1728)
    assert frame.groupby(['acquisition','basis','mode','budget']).size().eq(6).all()
    assert (frame.failures==frame.wrong+frame.missing).all()
    totals = frame.groupby(['budget','mode'])[['requests','revisions','wrong','missing','failures','busy','first_sum']].sum()
    totals['mean_busy'] = totals.busy/totals.requests
    totals['mean_first'] = totals.first_sum/totals.requests
    totals.to_csv(folder/'send_totals.csv')
    print(totals.drop(columns=['busy','first_sum']).round(3).to_string())
    if smoke:
        return
    rows = []
    design = weights(16,length=4,trials=20000,seed=514198)
    deviations = []
    for budget in (11,22,63):
        block = frame[frame.budget==budget].groupby(['acquisition','mode']).sum(numeric_only=True)
        for metric in ['failures','first_sum','busy']:
            if budget != 11 and metric != 'failures':
                continue
            scale = (1000 if metric=='failures' else 1) / 1920000
            wide = block[metric].unstack()
            assert len(wide) == 16
            for baseline in ['all','change']:
                effect = scale*(wide[baseline]-wide.retain).to_numpy()
                estimate = effect.sum()
                samples = design @ effect
                spread = samples.std(ddof=1)
                deviations.append((samples-estimate)/spread if spread else samples*0)
                rows.append(dict(budget=budget,reference=baseline,metric=metric,estimate=estimate,spread=spread))
    result = pd.DataFrame(rows)
    critical = np.quantile(np.abs(np.column_stack(deviations)).max(axis=1),.95)
    result['lower'] = result.estimate-critical*result.spread
    result['upper'] = result.estimate+critical*result.spread
    result.to_csv(folder/'send_intervals.csv',index=False)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    parser.add_argument('--timing',action='store_true')
    options = parser.parse_args()
    small = options.phase=='smoke'
    destination = HOME / ('reservation_smoke' if small else 'reservation_series')
    destination.mkdir(exist_ok=True)
    if options.timing:
        timing(small,destination)
    summarize(small,destination)
