from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from feedback_link import HOME, DEADLINE, SCALE, serve, weights


def align(data, service, cutoff):
    times, bits, truth = data[:,:,:2], data[:,:,2:4], data[:,:,4]
    log = np.full_like(times, -1)
    reference, total = serve(times,bits,service,5,cutoff,log)[:2]
    starts = np.where(log >= 0, cutoff - (cutoff-log)//service*service, -1)
    assert np.all((log < 0) | ((times <= log) & (log <= starts) & (starts <= cutoff)))
    ordered = np.sort(starts.reshape(len(starts), -1), axis=1)
    assert np.all((ordered[:,:-1] < 0) | (np.diff(ordered,axis=1) >= service))
    assert total == (log >= 0).sum()
    first = starts.max(axis=2)
    current = np.where(log[:,:,1]>=0, 1, np.where(log[:,:,0]>=0, 0, -1))
    version = np.where((times[:,:,1] >= 0) & (times[:,:,1] <= first), 1, np.where(first>=0, 0, -1))
    assert (version>=current).all()
    assert np.array_equal(np.where(current<0,-1,np.where(current==1,bits[:,:,1],bits[:,:,0])),reference)
    aligned = np.where(version<0,-1,np.where(version==1,bits[:,:,1],bits[:,:,0]))
    assert np.array_equal(aligned<0,reference<0)
    duplicates = (starts[:,:,0]>=0) & (starts[:,:,1]>=0) & (times[:,:,1]<=starts[:,:,0])
    slotted, sent = serve(times,bits,service,8,cutoff)[:2]
    assert np.array_equal(slotted<0,reference<0)
    return dict(requests=truth.size, missing=int((reference<0).sum()), original=int((reference!=truth).sum()),
                aligned=int((aligned!=truth).sum()), slotted=int((slotted!=truth).sum()), packets=total,
                aligned_packets=total-int(duplicates.sum()), slot_packets=sent, newer=int((version>current).sum()),
                corrected=int(((aligned==truth)&(reference!=truth)).sum()), reversed=int(((aligned!=truth)&(reference==truth)).sum()),
                different=int((aligned!=slotted).sum()))


def evaluate(phase):
    allowance = pd.read_csv(HOME/'hardware.csv').set_index('rounds').loc[9,'overhead_max']
    cutoff = DEADLINE - round(allowance*SCALE)
    records = []
    for confirm in (False, True):
        folder = HOME / (('link_confirm_' if confirm else 'link_') + phase)
        protocol = json.loads((folder/'protocol.json').read_text())
        assert sha256((folder/'streams.npz').read_bytes()).hexdigest()==protocol['trace_hash']
        with np.load(folder/'streams.npz') as archive:
            traces = {key:archive[key] for key in archive.files}
        methods = list(protocol['methods'].values()) if confirm else ['weighted']
        for collection in (1, 2):
            units = sorted({name.split('/')[0] for group,name in protocol['jobs'] if group==collection})
            for pos in range(0,len(units),2):
                for repeat in (0,1):
                    for method in methods:
                        prefix = method+'_' if confirm else ''
                        data = np.stack([traces[f'{prefix}{collection}_{unit}_{basis}_{repeat}'] for unit in units[pos:pos+2]
                                         for basis in ('X', 'Z')],axis=1)
                        for service in (15000000, 20000000, 25000000):
                            result = align(data, service, cutoff)
                            records.append(dict(confirm=confirm,collection=collection,method=method,pair=pos//2,
                                                repeat=repeat, service=service/SCALE, **result))
    data = pd.DataFrame(records)
    assert (data.original-data.aligned == data.corrected-data.reversed).all()
    assert (data.aligned_packets<=data.packets).all()
    data.to_csv(folder/'alignment_pairs.csv', index=False)
    keys = ['confirm','collection','method','service']
    totals = data.drop(columns=['repeat','pair']).groupby(keys).sum()
    rows = []
    for key, block in data.groupby(keys):
        aggregate = block.groupby('pair').sum(numeric_only=True)
        draws = weights(len(aggregate),length=2,trials=100 if phase=='smoke' else 20000)
        factor = 1000/aggregate.requests.sum()
        gain = (aggregate.original-aggregate.aligned).to_numpy()*factor
        lower, upper = np.quantile(draws@gain,[.025,.975])
        rows.append(dict(zip(keys,key), **totals.loc[key].to_dict(), gain=gain.sum(), lower=lower, upper=upper))
    summary = pd.DataFrame(rows)
    summary.to_csv(folder/'alignment.csv',index=False)
    print(summary.query('service==2').round(3).to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable assertions')
    evaluate(parser.parse_args().phase)
