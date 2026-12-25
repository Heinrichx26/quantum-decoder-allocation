from experiment import np, config, cached, read_cache, save_npz, sample_groups, RESULTS
from shorten import ATTEMPTS,LIMIT,subset
from exact_mass import compare
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
import pandas as pd
import argparse


def run_group(group,stage):
    stored=read_cache('contraction/'+stage,group)
    source=read_cache('candidates','full-15/'+group)
    bundle=subset(source,stored['indices'],17)
    del source
    report=[]
    for count,key in [(5,'joint'),(17,'deep')]:
        mode=4+3*(ATTEMPTS-1)
        ratio=stored[key]
        valid=~np.isnan(ratio)
        decisions,stats,times=compare(bundle,count-2,mode,limit=LIMIT,decision_only=True)
        assert np.array_equal(np.isnan(decisions),~valid)
        assert np.array_equal(decisions[valid]<0,ratio[valid]<0)
        assert np.array_equal(stats[:,:5],stored[key+'_stats'][:,:5])
        work=stats[valid,4]
        executed=stats[valid,5]
        assert np.all(executed<=work)
        values={'group':group,'distance':config(group)[1],'rounds':config(group)[3],'count':count,'shots':len(valid),
                'eligible':(work>0).sum(),'early':(work>executed).sum(),'full_updates':work.sum(),
                'actual_updates':executed.sum(),'limit_fallback':(~valid).sum(),'checked':valid.sum(),
                'early_us':times.sum(),'full_us':np.nan}
        if stage!='held':
            regular,profile,duration=compare(bundle,count-2,mode,limit=LIMIT)
            assert np.allclose(regular,ratio,equal_nan=True,atol=1e-7)
            values['full_us']=duration.sum()
        report.append(values)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('smoke','validation','held'))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    all_groups=sample_groups({'smoke':'smoke','validation':'familiar','held':'all'}[args.stage])
    with ProcessPoolExecutor(min(len(all_groups),args.workers,max(1,os.cpu_count()//2))) as pool:
        jobs=[pool.submit(run_group,group,args.stage) for group in all_groups]
        frame=pd.DataFrame([row for job in as_completed(jobs) for row in job.result()])
    frame.sort_values(['group','count']).to_csv(RESULTS/'benchmark'/args.stage/'decision.csv',index=False)
    print(frame.groupby('count')[['shots','eligible','early','full_updates','actual_updates','early_us','full_us']].sum(min_count=1).to_string())
