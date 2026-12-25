from experiment import np, cached, read_cache, save_npz, sample_groups, selection, config, split, RESULTS
from exact_mass import compare
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import argparse
import pandas as pd


POLICIES=('saving','prior','combined')
LIMIT=65536
ATTEMPTS=12


def subset(bundle,shots,count):
    size=bundle['predictions'].shape[1]
    rows=csr_matrix((np.ones(len(bundle['columns']),np.uint8),bundle['columns'],bundle['rows']),
                    shape=(len(bundle['rows'])-1,len(bundle['weights'])))
    smaller=rows[(size*np.arange(count)[:,None]+shots).ravel()]
    return dict(bundle,rows=smaller.indptr,columns=smaller.indices,predictions=bundle['predictions'][:count,shots])


def reduce(group,stage):
    bundle=read_cache('candidates','full-15/'+group)
    evidence=read_cache('evidence',group)
    mass=read_cache('refine',group)
    part={'validation':'validation','smoke':'train','held':('test' if split(group)=='familiar' else split(group))}[stage]
    target=np.arange(len(mass['deep']))[selection(group,part)]
    storage={}
    report=[]
    for key,count,fallback in [('joint',5,'narrow'),('deep',17,'wide')]:
        shots=target[np.isnan(mass[key][target])]
        if stage=='smoke':
            shots=shots[:32]
        storage[key+'_index']=shots
        if not len(shots):
            continue
        small=subset(bundle,shots,count)
        wrong=evidence['wrong'][shots]
        agree=(small['predictions']==small['predictions'][1]).all(axis=0)
        original=mass[fallback][shots]
        if stage=='smoke':
            assert np.isnan(compare(small,count-2,3,limit=LIMIT)[0]).all()
        for policy,name in enumerate(POLICIES):
            mode=4+3*(ATTEMPTS-1)+policy
            ratio,stats,elapsed=compare(small,count-2,mode,limit=LIMIT)
            assert not np.any(np.isposinf(ratio)&~agree)
            assert np.all(stats[~np.isnan(ratio),4]<=LIMIT)
            assert np.all((stats[:,5]>0)|(np.isnan(ratio)))
            storage[key+'_'+name]=ratio.astype(np.float32)
            storage[key+'_'+name+'_stats']=stats.astype(np.int32)
            storage[key+'_'+name+'_us']=elapsed.astype(np.float32)
            decision=np.where(np.isnan(ratio),original,ratio)<0
            costs=elapsed+np.isnan(ratio)*mass[fallback+'_us'][shots]
            report.append(dict(part=part,group=group,distance=config(group)[1],rounds=config(group)[3],method=name,count=count,
                shots=len(shots),solved=np.isfinite(ratio).sum(),limited=np.isnan(ratio).sum(),cuts=stats[:,5].sum(),
                original=(wrong^(original<0)).sum(),errors=(wrong^decision).sum(),us=costs.sum(),
                old_us=(mass[key+'_us'][shots]+mass[fallback+'_us'][shots]).sum()))
    save_npz(cached('shorten/'+stage,group),storage)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','validation','held'])
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.stage=='held':
        work=sample_groups('all')
    else:
        work=sample_groups('smoke' if args.stage=='smoke' else 'familiar')
    with ProcessPoolExecutor(min(len(work),args.workers,max(1,os.cpu_count()//2))) as pool:
        jobs=[pool.submit(reduce,group,args.stage) for group in work]
        frame=pd.DataFrame([row for job in as_completed(jobs) for row in job.result()])
    frame.sort_values(['part','group','count','method']).to_csv(RESULTS/'shorten'/args.stage/'summary.csv',index=False)
    print(frame.groupby(['count','method'])[['shots','limited','original','errors','cuts','us','old_us']].sum().round())
