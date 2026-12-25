from experiment import np, config, load, cached, save_npz, sample_groups, RESULTS
from stream_trace import LIB, prepare, ctypes
from wall_run import target
from argparse import ArgumentParser
from time import perf_counter
import pandas as pd


LAYER=LIB.layer_profile
LAYER.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*12


def verify(group,shots,output,stages):
    assert np.all(np.isfinite(output)) and np.all(output[:,[0,3]]<=output[:,[2,5]])
    expected=target(group,shots)
    assert np.array_equal(output[:,[1,4,6,8]],expected[:,[3,4,0,0]])
    elapsed,votes,scores=stages.transpose(2,0,1)
    valid=np.isfinite(elapsed)
    trigger=(votes[:,:4]!=votes[:,[0]]).any(axis=1)
    assert valid[:,:4].all() and np.all(valid[:,4:]==trigger[:,None])
    assert np.all(np.diff(elapsed,axis=1)[valid[:,1:]]>=0)
    assert np.array_equal(np.nansum(votes,axis=1),output[:,11])
    chosen=np.nanargmin(scores,axis=1)
    assert np.array_equal(votes[np.arange(len(shots)),chosen],output[:,9])
    assert np.all(np.nanmax(elapsed,axis=1)<=output[:,10])
    with np.load(cached('evidence',group)) as record:
        answers=record['base'][shots,None]^record['oppose'][shots]
        mask=valid[:,:51]
        assert np.array_equal(answers[mask],votes[:,:51][mask])
        original=record['energy'][shots]
        difference=scores[:,:51]-scores[:,[0]]
        assert np.allclose(difference[mask],(original-original[:,[0]])[mask],atol=0.0002)
    return trigger


def run(group,stage):
    small=stage=='smoke'
    start=perf_counter()
    packed,size,arrays,order=prepare(group,100)
    warm,calibration,count=(16,32,100) if small else (40,200,1000)
    begin=45250 if small else 44000
    shots=np.r_[np.arange(40500-warm,40500+calibration),np.arange(begin,begin+count)]
    raw=np.ascontiguousarray(packed[shots])
    output=np.full((len(raw),12),np.nan)
    stages=np.full((len(raw),100,3),np.nan)
    status=LAYER(*size,len(raw),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,output,stages]])
    if status:
        raise RuntimeError(group)
    triggered=verify(group,shots,output,stages)
    values=load(group)
    truth=values['truth'][shots]
    save_npz(cached('service/'+stage+'/layered',group),dict(shot=shots[warm:],truth=truth[warm:],
        elapsed=stages[warm:,:,0],votes=np.nan_to_num(stages[warm:,:,1],nan=-1).astype(np.int8),
        scores=stages[warm:,:,2],output=output[warm:],calibration=calibration,
        libra=values['libra'][shots[warm:]],harmony=values['harmony'][shots[warm:]]))
    test=output[-count:]
    target_bits=truth[-count:]
    active=triggered[-count:]
    result=dict(group=group,distance=config(group)[1],shots=count,triggers=active.sum(),seconds=perf_counter()-start)
    for key,column in [('five',1),('full',4),('fast',6),('layer100',9)]:
        result[key]=np.count_nonzero(test[:,column]!=target_bits)
        result[key+'_us']=test[:,column+1].mean()
    return result


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    groups=sample_groups('smoke' if stage=='smoke' else 'all')
    np.random.default_rng(5822).shuffle(groups)
    rows=[]
    for index,group in enumerate(groups):
        rows.append(run(group,stage))
        if stage=='smoke' or (index+1)%10==0:
            print(index+1,rows[-1],flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(RESULTS/'service'/stage/'layered.csv',index=False)
    print(frame.groupby('distance').sum(numeric_only=True).round(1).to_string())
