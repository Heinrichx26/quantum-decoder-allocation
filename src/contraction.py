from experiment import np, read_cache, save_npz, cached, sample_groups, selection, split
from shorten import ATTEMPTS, LIMIT, subset
from exact_mass import compare
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import os


def compute(group,stage):
    path=cached('contraction/'+stage,group)
    if stage!='smoke' and path.exists():
        return group+' cached'
    part={'validation':'validation','smoke':'validation','held':('test' if split(group)=='familiar' else split(group))}[stage]
    region=selection(group,part) if stage!='smoke' else slice(30000,31000)
    shots=np.arange(50000)[region]
    data=read_cache('candidates','full-15/'+group)
    bundle=subset(data,shots,17)
    del data
    mass=read_cache('refine',group)
    out={'indices':shots}
    info=[]
    for count,level,key in [(5,'joint','narrow'),(17,'deep','wide')]:
        mode=4+3*(ATTEMPTS-1)
        odds,stats,cost=compare(bundle,count-2,mode,limit=LIMIT)
        assert np.allclose(odds[stats[:,5]==0],mass[level][shots][stats[:,5]==0],equal_nan=True,atol=1e-7)
        failed=np.isnan(odds)
        assert np.all(stats[~failed,4]<=LIMIT)
        out[level]=odds.astype(np.float32)
        out[level+'_us']=cost.astype(np.float32)
        out[level+'_stats']=stats.astype(np.int32)
        if count==5:
            best,profile,times=compare(bundle,count-2,mode,limit=LIMIT,maximize=True)
            assert np.array_equal(stats,profile) and np.array_equal(failed,np.isnan(best))
            if failed.any():
                trimmed=subset(bundle,np.flatnonzero(failed),count)
                best[failed]=compare(trimmed,count-2,0,limit=LIMIT,maximize=True)[0]
            out['best_region']=best.astype(np.float32)
        info.append((int((stats[:,5]>0).sum()),int(failed.sum()),round(cost.mean(),2)))
    save_npz(path,out)
    return group+' '+str(info)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','validation','held'])
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    work=sample_groups({'smoke':'smoke','validation':'familiar','held':'all'}[args.stage])
    with ProcessPoolExecutor(min(len(work),max(1,os.cpu_count()//2),args.workers)) as pool:
        jobs=[pool.submit(compute,group,args.stage) for group in work]
        for index,job in enumerate(as_completed(jobs),1):
            print(index,job.result(),flush=True)
