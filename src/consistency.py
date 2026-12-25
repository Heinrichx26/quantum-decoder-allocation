from experiment import np, cached, read_cache, load, save_npz, RESULTS, config, split, sample_groups
from transfer import MODE, compare, subset, refine
from candidates import collect_prepared,source
from concurrent.futures import ProcessPoolExecutor,as_completed
from argparse import ArgumentParser
import os
import pandas as pd


def retrace(group,smoke):
    saved=read_cache('contraction/held',group)
    output=[]
    raw=read_cache('candidates','full-15/'+group)
    for tag,count in [('joint',5),('deep',17)]:
        cuts=np.flatnonzero(saved[tag+'_stats'][:,5]>0)
        if smoke:
            cuts=cuts[:48]
        if not len(cuts):
            continue
        compact=subset(raw,saved['indices'][cuts],count)
        odds,profile,cost=compare(compact,count-2,MODE,incremental=True)
        assert np.array_equal(profile,saved[tag+'_stats'][cuts])
        assert np.array_equal(odds.astype(np.float32),saved[tag][cuts],equal_nan=True)
        output.append(dict(group=group,distance=config(group)[1],count=count,checks=len(cuts),cuts=profile[:,5].sum(),
            incomplete=np.isnan(odds).sum(),increment_us=cost.sum()))
    return output


def priors(group,smoke):
    subset_name='smoke' if smoke else 'held'
    saved=read_cache('contraction/held',group)
    length=100 if smoke else 4000
    index=np.arange(length) if smoke else saved['indices'][-length:]
    packed,main,extra,alternate,matrices,mapping=source(group)
    fresh=collect_prepared(group,packed[index],15,main,extra,main,matrices,mapping,alternate_member=16)
    archive=read_cache('candidates','full-15/'+group)
    assert np.array_equal(archive['predictions'][1:,index],fresh['predictions'][1:])
    original=load(group)
    out=dict(shot=index,truth=original['truth'][index],libra=original['libra'][index],harmony=original['harmony'][index],base=fresh['predictions'][1])
    for name,count in [('joint',5),('deep',17)]:
        for tag,use_union in [('single',False),('union',True)]:
            answer=refine(fresh,count,support=use_union)
            out[tag+str(count)]=answer['pred']
            out[tag+str(count)+'_limited']=answer['fallback']
        if smoke:
            out['dual'+str(count)]=refine(subset(archive,index,count),count)['pred']
        else:
            backup='narrow' if count==5 else 'wide'
            odds=saved[name][-length:]
            with np.load(cached('refine',group)) as record:
                out['dual'+str(count)]=out['base']^(np.where(np.isnan(odds),record[backup][index],odds)<0)
    save_npz(cached('prior_check/'+subset_name,group),out)
    return [dict(group=group,distance=config(group)[1],part=split(group),shots=length,
        **{key:int((value!=out['truth']).sum()) for key,value in out.items() if key not in ['shot','truth'] and not key.endswith('_limited')})]


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('mode',choices=['smoke','held'])
    parser.add_argument('kind',choices=['prior','width'])
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    small=args.mode=='smoke'
    groups=sample_groups('smoke' if small else 'all')
    task=retrace if args.kind=='width' else priors
    with ProcessPoolExecutor(min(args.workers,len(groups),max(1,(os.cpu_count() or 2)//2))) as pool:
        jobs=[pool.submit(task,group,small) for group in groups]
        frame=pd.DataFrame([item for job in as_completed(jobs) for item in job.result()])
    path=RESULTS/'benchmark'/args.mode/(args.kind+'_validation.csv')
    frame.sort_values('group').to_csv(path,index=False)
    print(frame.groupby('distance').sum(numeric_only=True).to_string())
