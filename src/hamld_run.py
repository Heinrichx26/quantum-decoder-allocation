from experiment import np, sample_groups, config, cached, read_cache, save_npz, load, DATA
from time import perf_counter_ns
import hamld_pybind11
import stim
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import os


def decode(group,stage):
    record=load(group,'detectors')
    dem=stim.DetectorErrorModel(record['base_dem'].tobytes().decode()).flattened()
    folder=DATA/'models'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(group.replace('/','-')+'.dem')
    path.write_bytes(record['base_dem'].tobytes())
    assert stim.DetectorErrorModel.from_file(os.path.relpath(path))==dem
    decoder=hamld_pybind11.HAMLDCpp_from_file(os.path.relpath(path),'hyperedge_topk',1000.,1,dem.num_detectors)
    shots=read_cache('paired',group)['indices']
    size={'smoke':4,'pilot':16,'sample':{3:500,5:150,7:64}[config(group)[1]],'paired':len(shots)}[stage]
    entry=shots[:size] if stage in ('sample','paired') else np.arange(size)
    events=np.unpackbits(record['detection_events'][entry],axis=1,bitorder='little')
    assert events.shape[1]==dem.num_detectors and dem.num_observables==1
    assert decoder.decode([False]*dem.num_detectors)[0]==[False]
    duration=[]
    answers=[]
    valid=[]
    for event in events:
        start=perf_counter_ns()
        output,weight,confidence=decoder.decode(event.astype(bool).tolist())
        duration.append((perf_counter_ns()-start)*1e-3)
        assert len(output)==1 and 0.5<=confidence<=1.0000001
        answers.append(output[0])
        valid.append(len(weight)>0)
    answers=np.asarray(answers)
    if stage=='smoke':
        assert np.array_equal(decoder.decode_batch(events.astype(bool).tolist()),answers[:,None])
    save_npz(cached('hamld/'+stage,group),dict(indices=entry,answers=answers,valid=np.array(valid),us=np.array(duration)))
    return group,size,sum(valid),round(np.mean(duration)*1e-3,2),round(np.max(duration)*1e-3,2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','sample','paired'])
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    work=sample_groups('smoke') if args.stage in ('smoke','pilot') else sample_groups('familiar')+sample_groups('unseen')
    with ProcessPoolExecutor(min(len(work),max(1,os.cpu_count()//2),args.workers)) as pool:
        jobs=[pool.submit(decode,group,args.stage) for group in work]
        for job in as_completed(jobs):
            print(*job.result(),flush=True)
