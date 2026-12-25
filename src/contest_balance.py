from argparse import ArgumentParser
import numpy as np
import pandas as pd
from experiment import RESULTS, cached, load, config, sample_groups
from service_stats import resample


LAYERS=('layer4','layer17','layer100')


def inspect(stage):
    home=RESULTS/'service'/stage
    stats=pd.read_csv(home/'contest.csv').set_index(['group','method'])
    source=sample_groups('smoke' if stage=='smoke' else 'all')
    assert len(stats)==5*len(source) and stats.index.is_unique
    records=[]
    for group in source:
        with np.load(cached('service/'+stage+'/contest',group)) as trial:
            truth=trial['truth']
            assert np.array_equal(load(group)['truth'][trial['shot']],truth)
            assert not np.intersect1d(trial['calibration'],trial['shot']).size
            assert len(np.unique(trial['shot']))==len(truth)
            for method,settings,trace in zip(trial['order'],trial['settings'],trial['result']):
                row=stats.loc[group,method]
                _,period,deadline,*rest=settings
                assert np.isclose(period,row.period) and np.isclose(deadline,row.deadline)
                wait,answer,attempt,accepted,ready,finish=trace.T
                available=(answer>=0)&(ready<=deadline)
                complete=available&(finish<=deadline)
                assert np.all((answer>=0)==available) and np.all(finish>=ready)
                assert np.all(wait[1:]+1e-5>=finish[:-1]-period)
                work=(finish-wait).sum()*1e-6
                assert np.isclose(work,row.work_sec) and len(available)==row.shots
                assert np.count_nonzero(~complete)==row.overrun
                for output,mask in [('checkpoint',available),('return',complete)]:
                    miss=int((~mask).sum())
                    wrong=int(np.sum(mask&(answer!=truth)))
                    if output=='checkpoint':
                        assert miss==row.miss and wrong==row.wrong and miss+wrong==row.failed
                    records.append(dict(group=group,patch=config(group)[0],distance=config(group)[1],
                        output=output,method=method,shots=len(truth),miss=miss,wrong=wrong,work=work))
    return pd.DataFrame(records)


def compare(frame):
    indexed=frame.set_index(['method','group']).sort_index()
    fast=indexed.loc['fast']
    five=indexed.loc['five']
    contrasts=[]
    assert fast.index.equals(five.index) and (five.work>fast.work).all()
    for name in LAYERS:
        base=indexed.loc[name]
        assert base.index.equals(five.index) and (base.work>=fast.work).all()
        for cost in ('measured','balanced'):
            share=np.ones(len(base)) if cost=='measured' else np.minimum(1.,(base.work-fast.work)/(five.work-fast.work))
            part=base[['patch','distance','shots','output']].copy()
            part['reference']=name
            part['cost']=cost
            part['share']=share
            for column in ('miss','wrong','work'):
                part['ours_'+column]=fast[column]+share*(five[column]-fast[column])
                part['ref_'+column]=base[column]
            if cost=='balanced':
                assert (part.ours_work<=part.ref_work+1e-10).all()
            part['net_wrong']=part.ref_wrong-part.ours_wrong
            part['net_miss']=part.ref_miss-part.ours_miss
            part['net']=part.net_wrong+part.net_miss
            contrasts.append(part.reset_index())
    return pd.concat(contrasts,ignore_index=True)


def summarize(frame,reps):
    summary=[]
    for (output,cost,reference),part in frame.groupby(['output','cost','reference']):
        sums=part.sum(numeric_only=True)
        delta=part[['net_wrong','net']].to_numpy()
        groups=resample(delta,part.distance.to_numpy(),reps)
        sites=part.groupby('patch')[['net_wrong','net']].sum().to_numpy()
        patches=resample(sites,np.ones(len(sites)),reps)
        low,high=np.quantile(groups[:,1],[.025,.975])
        adj=.025/(2*len(LAYERS))
        paired=np.quantile(groups,adj,axis=0)
        patch_lower=np.quantile(patches,adj,axis=0)
        assert np.isclose(sums.net,sums.net_wrong+sums.net_miss)
        assert np.allclose(delta.sum(axis=0),sites.sum(axis=0))
        slope=sums.net_miss
        cross=-sums.net_wrong/slope if abs(slope)>1e-9 else np.nan
        summary.append(dict(output=output,cost=cost,reference=reference,shots=int(sums.shots),groups=len(part),
            share=part.share.mean(),ours_work=sums.ours_work,ref_work=sums.ref_work,
            ours_wrong=sums.ours_wrong,ref_wrong=sums.ref_wrong,ours_miss=sums.ours_miss,ref_miss=sums.ref_miss,
            net_wrong=sums.net_wrong,net_miss=sums.net_miss,net=sums.net,low=low,high=high,
            endpoint_lower=min(paired),patch_endpoint_lower=min(patch_lower),leave_min=sums.net-sites[:,1].max(),
            positive_cross=cross if cross>=0 else np.nan))
    return pd.DataFrame(summary)


def run(stage):
    home=RESULTS/'service'/stage
    traces=inspect(stage)
    frame=pd.concat([compare(part) for _,part in traces.groupby('output')],ignore_index=True)
    result=summarize(frame,200 if stage=='smoke' else 20000)
    checked=result.query('output=="checkpoint" and cost=="measured"').set_index('reference').sort_index()
    original=pd.read_csv(home/'contest_stats.csv').query('scope=="all"').set_index('reference').loc[checked.index]
    assert np.allclose(checked.net,original.net)
    assert np.allclose(checked.ours_work,original.work_sec)
    traces.to_csv(home/'contest_outputs.csv',index=False)
    frame.to_csv(home/'contest_mixtures.csv',index=False)
    result.to_csv(home/'contest_balance.csv',index=False)
    print(result.round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
