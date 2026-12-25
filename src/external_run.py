from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import ctypes
import json
import platform
from experiment import RESULTS, cached, np, save_npz
from series_run import prepare, cases, location, PERIOD, START, stim
from response import curve
from series_contrast import weights, summarize
import pandas as pd
import pymatching


SOURCE=Path(__file__).parent
BINARY=SOURCE/'vendor'/'external.dll'
DISPATCH=ctypes.CDLL(str(BINARY)).external
DISPATCH.argtypes=START.argtypes+[ctypes.c_char_p]
POLICIES=['pm_plain','pm_correlated','pm_progressive','region','prefix']


def reference(model,records):
    def predict(correlated,second):
        solver=pymatching.Matching.from_detector_error_model(model,enable_correlations=correlated)
        return solver.decode_batch(records,bit_packed_shots=True,enable_correlations=second)[:,0]
    return np.column_stack([predict(False,False),predict(True,True),predict(True,False)])


def verify(trace,order,official,full):
    levels=trace[:,:,12:15]
    stamps=trace[:,:,9:12]
    send=trace[:,:,5:8]
    assert np.isin(levels,[-1,0,1]).all()
    assert ((stamps>=0)==(levels>=0)).all() and ((send>=0)==(levels>=0)).all()
    assert (stamps>=send).all() and (send.max(axis=2)<=trace[:,:,1]).all()
    assert (send.max(axis=2)>=0).all() and (trace[:,:,0]>=0).all()
    assert np.all((send<0)|(send>=trace[:,:,0,None]))
    assert np.all((stamps[:,:,1:]<0)|(stamps[:,:,1:]>=stamps[:,:,:-1]))
    for mode,part,bits in zip(order,trace,levels):
        for worker in [0,1]:
            taken=np.flatnonzero(part[:,2]==worker)
            assert np.all(np.diff(taken)*PERIOD+part[taken[1:],0]+1e-5>=part[taken[:-1],1])
        if mode<=1:
            assert ((bits>=0).sum(axis=1)==1).all()
            assert np.array_equal(bits[:,mode],official[:,mode]),(mode,(bits[:,mode]!=official[:,mode]).sum())
        if mode==2:
            assert np.array_equal(bits[:,0],official[:,2]),(mode,(bits[:,0]!=official[:,2]).sum())
            assert np.array_equal(bits[:,1]<0,part[:,4]==5) and (bits[:,2]<0).all()
            assert np.all((bits[:,1]<0)|(bits[:,1]==official[:,1]))
        if mode>=3:
            assert (bits[:,0]>=0).all() and np.array_equal(bits[:,1]<0,part[:,4]==5)
            assert np.all((bits<0)|(bits==full))
            assert np.array_equal(bits[:,2]>=0,np.isin(part[:,4],[2,3,4]))
            if mode==4:
                assert (bits[:,2]<0).all()


def run(stage,group,order):
    target=cached('external/'+stage,group)
    if stage=='series' and target.exists():
        with np.load(target) as saved:
            assert np.array_equal(order,saved['order']) and saved['binary']==sha256(BINARY.read_bytes()).hexdigest()
        return
    with np.load(location(group)) as record,np.load(cached('capacity/'+stage+'/workers2',group)) as previous:
        shots=previous['shots']
        truth=record['truth'][shots]
        assert np.array_equal(truth,previous['truth'])
        full=previous['trace'][previous['order']==5][0,:,8:11]
        size,arrays,owners=prepare(record)
        model=stim.DetectorErrorModel(record['base_dem'].tobytes().decode())
        raw=record['detection_events'][shots]
        archived=record['base'][shots]
    with np.load(location('sample_00/'+group.split('/',1)[1])) as warm:
        packed=np.ascontiguousarray(np.vstack([warm['detection_events'][:64],raw]))
    trace=np.full((len(order),len(shots),16),-1.,np.float64)
    status=DISPATCH(*size,len(shots),packed.shape[1],2,len(order),PERIOD,
                    *[item.ctypes.data for item in [*arrays,packed,order,trace]],str(model).encode())
    if status:
        raise RuntimeError((group,status))
    official=reference(model,raw)
    verify(trace,order,official,full)
    keep=np.concatenate([trace[:,:,:5],trace[:,:,9:15]],axis=2)
    save_npz(target,dict(shots=shots,truth=truth,trace=keep,order=order,official=official,archived=archived,
                         binary=sha256(BINARY.read_bytes()).hexdigest()))
    print(group,len(shots),'verified',flush=True)


def analyze(stage,jobs):
    home=RESULTS/'external'/stage
    rows=[]
    checks=[]
    for group,order in jobs:
        path=cached('external/'+stage,group)
        with np.load(path) as saved,np.load(location(group)) as record:
            assert np.array_equal(order,saved['order'])
            truth=saved['truth']
            assert np.array_equal(truth,record['truth'][saved['shots']])
            official=saved['official']
            checks.append(dict(group=group,records=len(truth),plain_errors=(official[:,0]!=truth).sum(),
                correlated_errors=(official[:,1]!=truth).sum(),archive_errors=(saved['archived']!=truth).sum(),
                first_changes=(official[:,2]!=official[:,0]).sum(),archive_changes=(saved['archived']!=official[:,1]).sum(),
                sha256=sha256(path.read_bytes()).hexdigest()))
            for position,(mode,part) in enumerate(zip(order,saved['trace'])):
                frame,averages,_=curve(part,truth)
                rows.append(frame.assign(method=POLICIES[mode],group=group,experiment=int(group[7:9]),basis=group.split('/')[2],
                    shots=len(truth),repeat=position//len(POLICIES),active_us=(part[:,1]-part[:,0]).sum(),
                    position=position,band=averages['mean_miss']+averages['mean_wrong'],
                    fallback_errors=averages['miss_ones63'],skipped=(part[:,4]==5).sum()))
    table=pd.concat(rows,ignore_index=True)
    table.to_csv(home/'outcomes.csv',index=False)
    pd.DataFrame(checks).to_csv(home/'checks.csv',index=False)
    central=table.loc[table.deadline==63].copy()
    central['half']=central.wrong+central.miss/2
    central['zero']=central.wrong+central.fallback_errors
    central['eventual']=table.loc[np.isinf(table.deadline),'wrong'].to_numpy()
    metrics=['failed','wrong','miss','eventual','half','zero','band','active_us']
    totals=central.groupby('method')[['shots','skipped']+metrics].sum()
    totals.to_csv(home/'totals.csv')
    grouped=central.groupby(['method','experiment'])[metrics].sum()
    count=central.experiment.nunique()
    draws={size:weights(count,size) for size in [1,2,4] if size<=count}
    evidence=[]
    for method in POLICIES:
        if method=='region':
            continue
        diff=grouped.loc[method]-grouped.loc['region']
        for name in metrics:
            evidence.append(dict(reference=method,metric=name,**summarize(diff[name].to_numpy(),draws,4)))
    pd.DataFrame(evidence).to_csv(home/'paired.csv',index=False)
    print(totals.round(1).to_string())


def main(stage,stats):
    if not __debug__ or pymatching.__version__!='2.4.0' or stim.__version__!='1.15.0':
        raise RuntimeError('Use PyMatching 2.4.0, Stim 1.15.0 and enabled assertions')
    home=RESULTS/'external'/stage
    home.mkdir(parents=True,exist_ok=True)
    groups=cases(stage)
    rng=np.random.default_rng(829431)
    rng.shuffle(groups)
    jobs=[]
    for group in groups:
        first=rng.permutation(len(POLICIES))
        jobs.append((group,np.ascontiguousarray(np.r_[first,first[::-1]],np.int32)))
    archive=SOURCE/'deps'/'PyMatching-2.4.0'/'src'/'pymatching'
    paths=[BINARY,Path(__file__),SOURCE/'external.cpp',SOURCE/'dispatch.hpp',SOURCE/'build.py',SOURCE/'windows.cpp',
        SOURCE/'series_run.py',*SOURCE.glob('*.h'),*archive.rglob('*.cc'),*archive.rglob('*.h'),
        *[location(group) for group in set(groups+cases('smoke'))]]
    hashes={path.relative_to(RESULTS.parent).as_posix():sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
    protocol=dict(jobs=[(group,order.tolist()) for group,order in jobs],workers=2,receiver=1,period=PERIOD,
        read_us=63,methods=POLICIES,platform=platform.platform(),pymatching=pymatching.__version__,stim=stim.__version__,hashes=hashes)
    manifest=home/'protocol.json'
    if manifest.exists() and stage=='series':
        assert json.loads(manifest.read_text())==json.loads(json.dumps(protocol))
    else:
        manifest.write_text(json.dumps(protocol,indent=2))
    if not stats:
        for group,order in jobs:
            run(stage,group,order)
    analyze(stage,jobs)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    parser.add_argument('--stats',action='store_true')
    options=parser.parse_args()
    main(options.stage,options.stats)
