from experiment import load, sample_groups, config, save_npz, cached, read_cache, split, np
from time import perf_counter_ns
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import os
import stim
from ldpc.ckt_noise import detector_error_model_to_check_matrices
from forest import Forest
from gari import Gari
import local_statistics
import relay


def projected(engine,matrices):
    def decode(syndrome):
        corrections=engine.decode(syndrome)
        valid=np.array_equal(matrices.check_matrix@corrections%2,syndrome)
        return int((matrices.observables_matrix@corrections)[0]%2),valid
    return decode


def compute(group,smoke):
    path=cached('smoke/paired' if smoke else 'paired',group)
    if path.exists() and not smoke:
        return group+' cached'
    size=24 if smoke else (2000 if config(group)[3]==10 else 1000)
    indices=np.arange(size)+(0 if smoke else 40000)
    raw=load(group,'detectors')
    dem=stim.DetectorErrorModel(raw['base_dem'].tobytes().decode())
    events=np.unpackbits(raw['detection_events'][indices],axis=1,bitorder='little')
    matrices=detector_error_model_to_check_matrices(dem)
    assert (matrices.edge_check_matrix@matrices.hyperedge_to_edge_matrix!=matrices.check_matrix).nnz==0
    assert (matrices.edge_observables_matrix@matrices.hyperedge_to_edge_matrix!=matrices.observables_matrix).nnz==0
    methods={'gari':Gari(matrices),'lsd':projected(local_statistics.make(matrices),matrices),
             'forest':Forest(matrices)}
    if config(group)[3]==10:
        methods['relay']=projected(relay.make(matrices),matrices)
    truth=load(group)['truth'][indices]
    result={'indices':indices}
    report=[]
    for name,decode in methods.items():
        answers=np.empty(size,np.int8)
        valid=np.empty(size,bool)
        elapsed=np.empty(size,np.float64)
        assert decode(np.zeros(events.shape[1],np.uint8))[0]==0
        for index,syndrome in enumerate(events):
            start=perf_counter_ns()
            answers[index],valid[index]=decode(syndrome)
            elapsed[index]=(perf_counter_ns()-start)*1e-3
        assert np.all((answers==0)|(answers==1))
        result[name]=answers
        result[name+'_ok']=valid
        result[name+'_us']=elapsed
        report.append((name,int(np.sum(~valid)),int(np.sum((answers!=truth)&valid)),int(np.median(elapsed))))
    save_npz(path,result)
    return group+' '+str(report)


def mute():
    with open(os.devnull,'w') as sink:
        os.dup2(sink.fileno(),1)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['smoke','all'],default='smoke')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    cases=[group for group in sample_groups(args.stage) if split(group)!='duration']
    with ProcessPoolExecutor(min(len(cases),args.workers,max(1,os.cpu_count()//2)),initializer=mute) as pool:
        jobs={pool.submit(compute,group,args.stage=='smoke'):group for group in cases}
        for job in as_completed(jobs):
            print(job.result(),flush=True)
