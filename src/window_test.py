import ctypes
from argparse import ArgumentParser
from pathlib import Path
from experiment import RESULTS, config, load, cached, read_cache, sample_groups, save_npz, np
from stream_trace import prepare
from exact_mass import compare
from scipy.sparse import csc_matrix, csr_matrix, vstack
import pandas as pd


MODULE=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'windows.dll'))
PROFILE=MODULE.window_profile
PROFILE.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*12+[ctypes.c_int]


def check(raw,size,arrays,owners,record,output):
    detectors,edges,faults=size
    offsets,rows,obs,weights,mapping=arrays[:5]
    matrix=csc_matrix((np.ones(len(rows),np.uint8),rows,offsets),shape=(detectors,faults))
    expected=np.unpackbits(raw,axis=1,count=detectors,bitorder='little')
    selections=[]
    for index in range(3):
        start=record[:,index-1] if index else np.zeros(len(raw),int)
        finish=record[:,index]
        width=np.arange(record.shape[1]-3)
        columns=record[:,3:][(width>=start[:,None])&(width<finish[:,None])]
        selected=csr_matrix((np.ones(len(columns),np.uint8),columns,np.r_[0,np.cumsum(finish-start)]),shape=(len(raw),faults))
        selected.sum_duplicates()
        assert selected.data.max(initial=0)<=1
        active=(output[:,5]>=0) if index==2 else np.ones(len(raw),bool)
        syndrome=(selected@matrix.T).toarray()%2
        label=(selected@obs)%2
        assert np.array_equal(syndrome[active],expected[active])
        assert np.array_equal(label[active],output[active,5 if index==2 else index])
        if index==0:
            valid=output[:,4]>=0
            assert np.array_equal(selected[valid][:,mapping[:edges]]@owners[1][3],output[valid,4])
        selections.append(selected)
    stacked=vstack(selections,format='csr')
    bundle=dict(rows=stacked.indptr,columns=stacked.indices,logical=obs,weights=weights,
        predictions=output[:,[0,1,5]].T,det_offsets=offsets,det_rows=rows)
    for choice in [1,2,3]:
        scores,stats,_=compare(bundle,max(choice-2,0),mode=3,alternate=choice!=1)
        valid=(output[:,5]>=0) if choice==3 else np.ones(len(raw),bool)
        assert np.array_equal(stats[valid,0],output[valid,12+choice])
        assert np.array_equal(scores[valid]<0,output[valid,6+choice]<0)


def run(group,shots,verify=0):
    packed,size,arrays,owners=prepare(group,1)
    raw=np.ascontiguousarray(packed[shots])
    trace=np.full((len(raw),20),np.nan)
    cap=3*size[0]+3 if verify else 0
    exported=np.zeros((len(raw),cap),np.int32) if verify else None
    status=PROFILE(*size,len(raw),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,trace]],
                   exported.ctypes.data if verify else None,cap)
    if status:
        raise RuntimeError((group,status))
    assert np.isfinite(trace[:,:7]).all() and np.all(trace[:,2]<=trace[:,3])
    if verify:
        check(raw[:verify],size,arrays,owners,exported[:verify],trace[:verify])
    return trace


def report(group,shots,trace):
    votes=load(group)
    truth=votes['truth'][shots]
    with np.load(cached('evidence',group)) as data:
        native=data['base'][shots]
    first=trace[:,0].astype(int)
    primary=trace[:,1].astype(int)
    row=dict(group=group,shots=len(truth),native=(truth!=native).sum(),plain=(truth!=first).sum(),
        corr=(truth!=primary).sum(),changed=(primary!=native).sum(),fallback=(trace[:,4]<0).sum(),
        plain_us=trace[:,2].mean(),corr_us=trace[:,3].mean(),libra=(votes['libra'][shots]!=truth).sum())
    for level in (1,2,3,4):
        odds=trace[:,6+level if level<=3 else 19]
        bit=primary^(odds<0)
        row['err'+str(level)]=(truth!=bit).sum()
        if level>3:
            continue
        elapsed=trace[:,6 if level==3 else 3]+trace[:,9+level]
        row['us'+str(level)]=elapsed.mean()
        row['p99_'+str(level)]=np.quantile(elapsed,.99)
        row['saved63_'+str(level)]=np.sum(((truth!=primary)*1-(truth!=bit)*1)*(elapsed<=63))
    return row


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot'])
    stage=parser.parse_args().stage
    smoke=stage=='smoke'
    groups=[group for group in sample_groups('familiar') if config(group)[3]==10 and (not smoke or config(group)[2]==0)]
    rows=[]
    for group in groups:
        shots=np.arange(500 if smoke else 12000)
        trace=run(group,shots,500 if smoke else 0)
        save_npz(cached('sectors/'+stage,group),dict(shots=shots,trace=trace))
        rows.append(report(group,shots,trace))
    results=pd.DataFrame(rows)
    results.to_csv(RESULTS/'sectors'/stage/'profile.csv',index=False)
    print(results.round(2).to_string(index=False))
