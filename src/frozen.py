from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from experiment import RESULTS, np, save_npz, cached
from series_data import location,cases
from series_run import BINARY, DISPATCH, PERIOD, NAMES, prepare, validate
from response import report
from series_contrast import summarize, weights
import pandas as pd
import stim


MODES=(1,2,5,9,10,13)


def trial(group,small,order,stage):
    calibration=('sample_00/' if small else 'sample_05/')+group.split('/',1)[1]
    path=cached('frozen/'+stage,group)
    count=3000 if small else 50000
    if path.exists() and not small:
        with np.load(path) as saved:
            assert np.array_equal(saved['order'],order) and saved['origin']==calibration
            return
    with np.load(location(calibration)) as prior,np.load(location(group)) as source:
        assert group!=calibration
        size,arrays,owners=prepare(prior)
        prior_circuit=stim.Circuit(prior['circuit_ideal'].tobytes().decode())
        circuit=stim.Circuit(source['circuit_ideal'].tobytes().decode())
        assert circuit==prior_circuit and circuit.num_detectors==size[0]
        raw=np.ascontiguousarray(np.vstack([prior['detection_events'][:64],source['detection_events'][:count]]))
        truth=source['truth'][:count]
    trace=np.full((len(order),count,16),-1.,np.float64)
    status=DISPATCH(*size,count,raw.shape[1],2,len(order),PERIOD,
        *[item.ctypes.data for item in [*arrays,raw,order,trace]])
    if status:
        raise RuntimeError((group,status))
    validate(trace,order,2)
    save_npz(path,dict(truth=truth,order=order,origin=calibration,trace=np.concatenate([trace[:,:,:5],trace[:,:,9:15]],axis=2)))
    print(group,flush=True)


def stats(stage,jobs):
    home=RESULTS/'frozen'/stage
    frames=[]
    counts=[]
    for group,order in jobs:
        with np.load(cached('frozen/'+stage,group)) as saved,np.load(location(group)) as source:
            trace=saved['trace']
            truth=saved['truth']
            assert np.array_equal(saved['order'],order) and np.array_equal(truth,source['truth'][:len(truth)])
            events=np.bitwise_count(source['detection_events'][:len(truth)]).sum(axis=1)
        frame,_=report(trace,order,truth,group,2)
        frames.append(frame)
        counts.append(dict(group=group,detectors=events.sum(),shots=len(truth)))
    raw=pd.concat(frames,ignore_index=True)
    raw['zero']=raw.wrong+raw.miss_ones63
    raw['half']=raw.wrong+.5*raw.miss
    data=raw[raw.deadline==63].copy()
    raw.drop(columns=['zero']).to_csv(home/'outcomes.csv',index=False)
    pd.DataFrame(counts).to_csv(home/'activity.csv',index=False)
    groupby=data.groupby(['experiment','method'])[['shots','failed','wrong','miss','half','zero','busy_us','rescued','spoiled','agreed_net','skipped','deferred','certified','capped','resolved']].sum()
    totals=groupby.groupby(level='method').sum()
    count=data.experiment.nunique()
    draws={size:weights(count,size) for size in [1,3,5] if size<=count}
    contrasts=[]
    for method in totals.index:
        if method=='region':
            continue
        delta=groupby.xs(method,level='method')-groupby.xs('region',level='method')
        for metric in ['failed','half','zero','wrong','miss','busy_us']:
            contrasts.append(dict(reference=method,metric=metric,**summarize(delta[metric].to_numpy(),draws,5)))
    pd.DataFrame(contrasts).to_csv(home/'paired.csv',index=False)
    groupby.to_csv(home/'groups.csv')
    totals.to_csv(home/'totals.csv')
    print(totals.round().to_string())


def main(stage,analyze):
    small=stage=='smoke'
    groups=cases('pilot')[:2] if small else cases('series')[2:]
    rng=np.random.default_rng(6883)
    rng.shuffle(groups)
    jobs=[]
    for group in groups:
        order=rng.permutation(MODES)
        jobs.append((group,np.ascontiguousarray(np.r_[order,order[::-1]],np.int32)))
    home=RESULTS/'frozen'/stage
    home.mkdir(exist_ok=True,parents=True)
    names=[Path(__file__),BINARY,Path(__file__).with_name('series_run.py'),*[location(group) for group in groups+(cases('smoke') if small else cases('series')[:2])]]
    protocol=dict(jobs=[(group,order.tolist()) for group,order in jobs],prior=0 if small else 5,workers=2,period=PERIOD,
        names=NAMES,hashes={path.relative_to(RESULTS.parent).as_posix():sha256(path.read_bytes()).hexdigest() for path in names})
    path=home/'protocol.json'
    if path.exists() and not small:
        assert json.loads(path.read_text())==json.loads(json.dumps(protocol))
    else:
        path.write_text(json.dumps(protocol,indent=2))
    if not analyze:
        for group,order in jobs:
            trial(group,small,order,stage)
    stats(stage,jobs)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','series'])
    parser.add_argument('--stats',action='store_true')
    args=parser.parse_args()
    main(args.stage,args.stats)
