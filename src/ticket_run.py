from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import platform
import sys
import json
import zlib
import ctypes
from experiment import RESULTS, config, cached, load, sample_groups, split, save_npz, np, path_for
from stream_trace import prepare
from window_test import MODULE
import pandas as pd


START=MODULE.tickets
START.argtypes=[ctypes.c_int]*7+[ctypes.c_double]+[ctypes.c_void_p]*12
METHODS=('native','prefix','region','second_only','two_priors','always','blossom','support','unfiltered')
PERIOD=11.
LIMITS=(11,22,33,46,63,80,110,220,500,1000)
CORE={3:2,5:4,7:8}


def samples(group,stage):
    if stage=='smoke':
        return np.arange(30500,32500)
    if stage=='pilot':
        return np.arange(32500,40000)
    return np.arange(40000 if split(group)=='familiar' else 0,50000)


def design(stage):
    names=[name for name in sample_groups('all') if config(name)[3]==10]
    if stage in ('smoke','pilot'):
        names=[name for name in names if split(name)=='familiar' and (stage=='pilot' or config(name)[2]==0)]
    if stage=='load':
        names=[name for name in names if config(name)[1]==5]
    return sorted(names)


def schedule(group,stage,workers):
    rng=np.random.default_rng(21171+zlib.crc32(group.encode())+workers)
    if stage=='load':
        sequence=rng.permutation([0,1,2,4,5])
    else:
        sequence=rng.permutation(len(METHODS))
    return np.ascontiguousarray(np.r_[sequence,sequence[::-1]],np.int32)


def verify(trace,order,workers,group,shots):
    issued=trace[:,:,5:8]
    received=trace[:,:,9:12]
    bits=trace[:,:,12:15]
    assert np.isin(bits,[-1,0,1]).all()
    assert np.array_equal(issued>=0,received>=0) and np.array_equal(issued>=0,bits>=0)
    full=trace[:,:,4]!=5
    assert np.array_equal(issued[:,:,1]>=0,full)
    assert np.all(received>=issued) and np.all(issued[:,:,1][full]>=issued[:,:,0][full])
    assert np.all(received[:,:,1][full]>=received[:,:,0][full])
    assert np.all((issued>=trace[:,:,0,None])|(issued<0))
    assert np.all(issued.max(axis=2)<=trace[:,:,1]) and (trace[:,:,0]>=0).all()
    assert np.array_equal(order,order[::-1])
    assert np.all((trace[:,:,2]>=0)&(trace[:,:,2]<workers))
    assert np.array_equal(bits[:,:,0]>=0,np.broadcast_to(order[:,None]!=0,bits.shape[:2]))
    assert np.array_equal(bits[:,:,2]>=0,(order[:,None]>=2)&(trace[:,:,4]!=1)&full)
    refine=bits[:,:,2]>=0
    assert (issued[:,:,2][refine]>=issued[:,:,1][refine]).all()
    assert (received[:,:,2][refine]>=received[:,:,1][refine]).all()
    with np.load(cached('evidence',group)) as evidence:
        native=evidence['base'][shots]
    ordinary=np.isin(order,[0,6])
    assert np.all(bits[ordinary,:,1]==native)
    compiled=~ordinary
    reference=bits[order==5,:,:2][0]
    assert np.all((bits[compiled,:,:2]==reference)|(bits[compiled,:,:2]<0))
    complete=bits[order==5,:,2]
    assert (complete==complete[:1]).all()
    equivalent=np.isin(order,[2,8])[:,None]&refine
    assert np.all((bits[:,:,2]==complete[0])|~equivalent)
    assert np.all((bits[:,:,2]==bits[:,:,1])|(trace[:,:,4]!=2))
    assert np.isin(trace[:,:,4],np.arange(6)).all()
    for run,trial in enumerate(trace):
        for idx in range(workers):
            owned=np.flatnonzero(trial[:,2]==idx)
            assert np.all(np.diff(owned)*PERIOD+trial[owned[1:],0]+1e-5>=trial[owned[:-1],1])


def summarize(group,shots,workers,order,trace,truth):
    rows=[]
    for trial,(mode,part) in enumerate(zip(order,trace)):
        service=part[:,1]-part[:,0]
        times=part[:,9:12]
        status=part[:,4]
        labels=part[:,12:15].astype(np.int8)
        final_time=times.max(axis=1)
        row=dict(group=group,patch=config(group)[0],distance=config(group)[1],workers=workers,
            method=METHODS[mode],repeat=trial//(len(order)//2),position=trial,first=shots[0],shots=len(shots),
            busy_us=service.sum(),wall_us=np.max(np.arange(len(shots))*PERIOD+final_time),
            p99_us=np.quantile(final_time,.99),p50_us=np.median(final_time),max_us=final_time.max(),
            skipped=(status==1).sum(),deferred=(status==5).sum(),certified=(status==2).sum(),overflow=(part[:,3]>0).sum(),
            capped=(status==3).sum(),exact=(status==4).sum(),backlog_us=part[:,0].sum())
        for deadline in (*LIMITS,np.inf):
            accepted=(times>=0)&(times<=deadline)
            depth=np.where(accepted[:,2],2,np.where(accepted[:,1],1,0))
            bit=labels[np.arange(len(depth)),depth]
            valid=accepted.any(axis=1)
            miss=~valid
            wrong=valid&(bit!=truth)
            failed=miss|wrong
            original=np.where(labels[:,1]>=0,labels[:,1],labels[:,0])
            strict=(final_time>deadline)|(np.where(labels[:,2]>=0,labels[:,2],original)!=truth)
            rows.append(dict(**row,deadline=deadline,wrong=wrong.sum(),miss=miss.sum(),failed=failed.sum(),
                         initial=((depth==0)&valid).sum(),updated=accepted[:,2].sum(),strict=strict.sum(),
                         fix=(accepted[:,2]&(bit==truth)&(original!=truth)).sum(),
                         harm=(accepted[:,2]&(bit!=truth)&(original==truth)).sum()))
    return rows


def block(group,stage,workers):
    shots=samples(group,stage)
    order=schedule(group,stage,workers)
    packed,size,arrays,owners=prepare(group,1)
    assert (np.diff(shots)==1).all() and shots[0] in (0,30500,32500,40000)
    warm=packed[shots[0]-64:shots[0]] if shots[0] else packed[:64]
    raw=np.ascontiguousarray(np.vstack((warm,packed[shots])))
    trace=np.full((len(order),len(shots),16),-1.,np.float64)
    begin=perf_counter()
    status=START(*size,len(shots),raw.shape[1],workers,len(order),PERIOD,
                 *[item.ctypes.data for item in [*arrays,raw,order,trace]])
    elapsed=perf_counter()-begin
    if status:
        raise RuntimeError((group,status))
    verify(trace,order,workers,group,shots)
    truth=load(group)['truth'][shots]
    folder='tickets/'+stage+'/workers'+str(workers)
    saved=trace
    save_npz(cached(folder,group),dict(shots=shots,truth=truth,order=order,trace=saved,period=PERIOD,elapsed=elapsed))
    print(group,workers,round(elapsed,2),flush=True)
    return summarize(group,shots,workers,order,saved,truth)


def main(stage):
    groups=design(stage)
    jobs=[(group,workers) for group in groups for workers in ((1,2,8) if stage=='load' else (CORE[config(group)[1]],))]
    if stage=='smoke':
        jobs.extend(('d5_at_q4_7/Z/r10',workers) for workers in [1,2,4,8])
    np.random.default_rng(40771).shuffle(jobs)
    home=RESULTS/'tickets'/stage
    home.mkdir(exist_ok=True,parents=True)
    source=Path(__file__).parent
    paths=[*source.glob('*.h'),source/'windows.cpp',source/'vendor'/'windows.dll',Path(__file__),
           *[path_for(group,kind) for group in groups for kind in ['detectors','votes']]]
    digests={path.relative_to(RESULTS.parent).as_posix():sha256(path.read_bytes()).hexdigest() for path in paths}
    protocol=dict(ordered=jobs,platform=platform.platform(),python=sys.version,processor=platform.processor(),
        period=PERIOD,deadlines=LIMITS,hashes=digests,method=METHODS,columns='wait finish worker overflow status first_send corr_send update_send spare first_receipt corr_receipt update_receipt first_bit corr_bit update_bit spare'.split())
    (home/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[]
    for group,workers in jobs:
        rows.extend(block(group,stage,workers))
    frame=pd.DataFrame(rows)
    frame.to_csv(home/'outcomes.csv',index=False)
    print(frame.query('deadline==63').groupby(['distance','workers','method'])[['shots','failed','wrong','miss','fix','harm','skipped','certified','busy_us']].sum().round().to_string())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','held','load'])
    main(parser.parse_args().stage)
