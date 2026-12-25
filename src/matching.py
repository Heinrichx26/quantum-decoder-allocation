from experiment import load, cached, save_npz, run
from time import perf_counter_ns
import numpy as np
import pymatching
import stim


def solver(dem, correlated):
    return pymatching.Matching.from_detector_error_model(dem,enable_correlations=correlated)


def parity_problem(dem, events):
    count=dem.num_detectors
    assert dem.num_observables==1 and count%8==0
    text=str(dem).replace('L0','D'+str(count))
    lifted=stim.DetectorErrorModel(text)
    assert lifted.num_detectors == count+1
    even=np.pad(events,((0,0),(0,1)))
    odd=even.copy()
    odd[:,-1]=1
    return lifted,even,odd


def run_batch(engine,events,correlated):
    return engine.decode_batch(events,bit_packed_shots=True,return_weights=True,enable_correlations=correlated)


def time_chunks(function,events):
    function(events[:32])
    blocks=[]
    duration=[]
    for start in range(0,len(events),250):
        block=events[start:start+250]
        begin=perf_counter_ns()
        blocks.append(function(block))
        duration.append((perf_counter_ns()-begin)/len(block)*1e-3)
    return np.concatenate(blocks), np.array(duration)


def features(dem,events):
    result={}
    lifted,even,odd=parity_problem(dem,events)
    for correlated,key in [(False,'mwpm'),(True,'corr')]:
        engine=solver(dem,correlated)
        def decode(block):
            preds,weight=run_batch(engine,block,correlated)
            return np.column_stack((preds[:,0],weight))
        answers,elapsed=time_chunks(decode,events)
        result[key]=answers[:,0].astype(np.uint8)
        result[key+'_w']=answers[:,1].astype(np.float32)
        result[key+'_us']=elapsed
        parity=solver(lifted,correlated)
        def constrained(block):
            return run_batch(parity,block,correlated)[1]
        zero,first=time_chunks(constrained,even)
        one,second=time_chunks(constrained,odd)
        gap=one-zero
        if not correlated:
            valid=np.abs(gap)>1e-3
            assert np.all((gap[valid]<0)==result[key][valid])
            assert np.max(np.abs(answers[:,1]-np.minimum(zero,one)))<1e-3
        result[key+'_gap']=gap.astype(np.float32)
        result[key+'_gap_us']=first+second
    return result


def measure(group,smoke):
    path=cached('smoke/matching' if smoke else 'matching',group)
    if path.exists() and not smoke:
        return group+' cached'
    raw=load(group,'detectors')
    events=raw['detection_events'][:500 if smoke else None]
    output=features(stim.DetectorErrorModel(raw['base_dem'].tobytes().decode()),events)
    output['density']=np.bitwise_count(events).sum(axis=1).astype(np.int16)
    assert all(np.isfinite(values).all() for values in output.values())
    save_npz(path,output)
    truth=load(group)['truth'][:len(events)]
    return group+' '+str([np.count_nonzero(output[name]!=truth) for name in ('mwpm','corr')])+' us '+str([round(float(np.median(value)),2) for name,value in output.items() if name.endswith('_us')])


if __name__=='__main__':
    run(measure)
