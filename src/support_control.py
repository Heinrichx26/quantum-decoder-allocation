from experiment import RESULTS, cached, config, np, read_cache, sample_groups, selection, split
from shorten import ATTEMPTS, LIMIT, subset
from exact_mass import compare
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import os
import pandas as pd


MODE=4+3*(ATTEMPTS-1)
STRIDE=1000


def best_in_region(bundle,count,union,induced,profile,stats,saved):
    union_max,union_stats,_=compare(bundle,count-2,MODE,limit=LIMIT,maximize=True,support_only=True)
    assert np.array_equal(profile,union_stats)
    assert np.array_equal(np.isnan(union_max),np.isnan(union))
    if count==5:
        induced_max=saved['best_region']
    else:
        induced_max,max_stats,_=compare(bundle,count-2,MODE,limit=LIMIT,maximize=True)
        assert np.array_equal(stats,max_stats)
        assert np.array_equal(np.isnan(induced_max),np.isnan(induced))
    missing=np.isnan(union_max)|np.isnan(induced_max)
    if missing.any():
        compact=subset(bundle,np.flatnonzero(missing),count)
        backup=compare(compact,count-2,0,limit=LIMIT,maximize=True)[0]
        for ratio in (union_max,induced_max):
            ratio[missing]=np.where(np.isnan(ratio[missing]),backup,ratio[missing])
    return union_max<0,induced_max<0


def compare_group(group,stage):
    saved=read_cache('contraction/'+stage,group)
    indices=saved['indices']
    part='test' if split(group)=='familiar' else split(group)
    if stage!='held':
        part=stage
    if stage!='smoke':
        assert np.array_equal(indices,np.arange(50000)[selection(group,part)])
    bundle=subset(read_cache('candidates','full-15/'+group),indices,17)
    predictions=bundle['predictions']
    with np.load(cached('evidence',group)) as evidence:
        wrong=evidence['wrong'][indices]
        assert np.array_equal(predictions[1],evidence['base'][indices])
    rows=[]
    for count,key,backup in [(5,'joint','narrow'),(17,'deep','wide')]:
        union,profile,duration=compare(bundle,count-2,MODE,limit=LIMIT,support_only=True)
        induced=saved[key]
        stats=saved[key+'_stats']
        if stage=='smoke':
            fresh,check,times=compare(bundle,count-2,MODE,limit=LIMIT)
            assert np.allclose(induced,fresh,equal_nan=True) and np.array_equal(check,stats)
        with np.load(cached('refine',group)) as mass:
            fallback=mass[backup][indices]
        conflict=(predictions[:count]!=predictions[1]).any(axis=0)
        direct=np.ones(len(indices),bool)
        for ratio,report in [(union,profile),(induced,stats)]:
            assert not (np.isinf(ratio)&conflict).any()
            assert (report[~np.isnan(ratio),4]<=LIMIT).all()
            assert (report[:,5]<=ATTEMPTS).all()
            direct&=(report[:,5]==0)&~np.isnan(ratio)
        assert (profile[direct,0]<=stats[direct,0]).all()
        assert not (direct&np.isfinite(union)&np.isposinf(induced)).any()
        before=wrong^(np.where(np.isnan(union),fallback,union)<0)
        after=wrong^(np.where(np.isnan(induced),fallback,induced)<0)
        original_best,expanded_best=best_in_region(bundle,count,union,induced,profile,stats,saved)
        original_error=wrong^original_best
        expanded_error=wrong^expanded_best
        additions=np.isposinf(union)&np.isfinite(induced)&direct
        shared=np.isfinite(union)&direct
        assert not ((before!=after)&direct&~(shared|additions)).any()
        assert len(indices)%STRIDE==0
        fields=dict(shots=np.ones(len(indices),int),union=before,induced=after,rescues=before&~after,
                    union_best=original_error,induced_best=expanded_error,
                    direct_union_best=direct&original_error,direct_induced_best=direct&expanded_error,
                    both_classes=shared,both_union=shared&before,both_induced=shared&after,
                    harms=~before&after,direct=direct,direct_union=before&direct,direct_induced=after&direct,
                    added_class=additions,added_union=additions&before,added_induced=additions&after,
                    union_fallback=np.isnan(union),induced_fallback=np.isnan(induced),
                    union_updates=profile[:,4]*direct,induced_updates=stats[:,4]*direct,
                    union_edges=profile[:,0]*direct,induced_edges=stats[:,0]*direct)
        frame=pd.DataFrame({key:values.reshape(-1,STRIDE).sum(axis=1) for key,values in fields.items()})
        rows.extend(frame.assign(group=group,part=part,distance=config(group)[1],count=count,start=indices[::STRIDE]).to_dict('records'))
    return rows


def summarize(frame,stage):
    rng=np.random.default_rng(35093)
    records=[]
    repeats=100 if stage=='smoke' else 4000
    totals=pd.read_csv(RESULTS/'benchmark'/stage/'groups.csv').set_index('group')
    for count,part in frame.groupby('count'):
        expected=totals['bounded'+str(count)].sort_index()
        assert expected.equals(part.groupby('group').induced.sum())
        if count==5:
            assert totals.best_region.sort_index().equals(part.groupby('group').induced_best.sum())
        contrasts=[('all','shots','union','induced'),('both_unpruned','direct','direct_union','direct_induced'),
                   ('new_class_unpruned','added_class','added_union','added_induced'),
                   ('both_classes_unpruned','both_classes','both_union','both_induced'),
                   ('expand_best','shots','union_best','induced_best'),('sum_union','shots','union_best','union'),
                   ('sum_induced','shots','induced_best','induced'),('joint','shots','union_best','induced'),
                   ('sum_induced_unpruned','direct','direct_induced_best','direct_induced'),
                   ('sum_union_unpruned','direct','direct_union_best','direct_union')]
        samples=np.zeros((repeats,len(contrasts)+2))
        interaction=part.induced_best-part.induced-(part.union_best-part.union)
        direct_interaction=part.direct_induced_best-part.direct_induced-(part.direct_union_best-part.direct_union)
        for name,blocks in part.groupby('group'):
            gains=np.column_stack([blocks[left]-blocks[right] for label,size,left,right in contrasts]+
                                  [interaction.loc[blocks.index],direct_interaction.loc[blocks.index]])
            assert np.array_equal(gains[:,0],blocks.rescues-blocks.harms)
            assert np.array_equal(gains[:,1],gains[:,2]+gains[:,3])
            draws=rng.integers(len(blocks),size=(repeats,len(blocks)))
            samples+=gains[draws].sum(axis=1)
        for index,(label,size,left,right) in enumerate(contrasts):
            lower,upper=np.quantile(samples[:,index],[.025,.975])
            records.append(dict(count=count,scope=label,shots=part[size].sum(),reference=left,method=right,
                                baseline=part[left].sum(),errors=part[right].sum(),net=part[left].sum()-part[right].sum(),
                                low=lower if stage!='smoke' else np.nan,high=upper if stage!='smoke' else np.nan))
        for column,label,size,values in [(-2,'interaction','shots',interaction),(-1,'interaction_unpruned','direct',direct_interaction)]:
            lower,upper=np.quantile(samples[:,column],[.025,.975])
            records.append(dict(count=count,scope=label,shots=part[size].sum(),net=values.sum(),
                                low=lower if stage!='smoke' else np.nan,high=upper if stage!='smoke' else np.nan))
    return pd.DataFrame(records)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','validation','held'])
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    work=sample_groups({'smoke':'smoke','validation':'familiar','held':'all'}[args.stage])
    with ProcessPoolExecutor(min(len(work),max(1,os.cpu_count()//2),args.workers)) as pool:
        jobs=[pool.submit(compare_group,group,args.stage) for group in work]
        frame=pd.DataFrame([row for job in as_completed(jobs) for row in job.result()])
    frame.sort_values(['count','group','start'],inplace=True)
    summary=summarize(frame,args.stage)
    path=RESULTS/'benchmark'/args.stage
    frame.to_csv(path/'support_blocks.csv',index=False)
    summary.to_csv(path/'support_effect.csv',index=False)
    print(summary[['count','scope','shots','baseline','errors','net','low','high']].to_string(index=False))
