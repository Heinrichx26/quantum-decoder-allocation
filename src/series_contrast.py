from argparse import ArgumentParser
from experiment import RESULTS,np
from response import PRIMARY, BAND
import pandas as pd


MEASURES=['failed','half','average','zero','one','best']


def weights(count,width):
    assert count%width==0
    generator=np.random.default_rng(83401+width)
    start=generator.integers(count,size=(20000,count//width))
    index=(start[:,:,None]+np.arange(width))%count
    return np.stack([(index==sample).sum(axis=(1,2)) for sample in range(count)],axis=1)


def summarize(values,draws,level):
    sample=values.sum()
    count=len(values)
    row=dict(net=sample,wins=(values>0).sum(),worst=values.min(),best=values.max(),
             early=values[:count//2].sum(),late=values[count//2:].sum(),leave_one=sample-values.max())
    for size,matrix in draws.items():
        resampled=matrix@values
        tail=.025/level
        row[f'low{size}'],row[f'high{size}']=np.quantile(resampled,[.025,.975])
        row[f'adjusted_low{size}']=np.quantile(resampled,tail)
        row[f'leave_{size}']=sample-np.convolve(values,np.ones(size),mode='valid').max()
    return row


def deadline_range(root,workers,part,comparator):
    groups=sorted(part.experiment.unique())
    with np.load(root/'steps.npz') as saved:
        rows=[]
        for method in sorted(set(part.method)):
            shifts=np.vstack([saved[f'{workers}_{method}_{sample}'] for sample in groups])
            values=pd.DataFrame(shifts,columns=['when','miss','wrong']).groupby('when').sum().sort_index().cumsum()
            values['method']=method
            values['total']=values.miss+values.wrong
            rows.append(values)
    merged=pd.concat(rows).reset_index().pivot(index='when',columns='method',values=['miss','wrong','total']).ffill()
    assert merged.index[0]==BAND[0] and not merged.isna().any().any()
    span=np.diff(np.r_[merged.index,BAND[1]])
    table=part.groupby('method')[['average','failed','wrong','miss','shots']].sum()
    assert np.allclose(merged.total.T@span/sum(span),table.average)
    at=merged.index.searchsorted(63,side='right')-1
    assert np.array_equal(merged.total.iloc[at],table.failed)
    output=[]
    for method in table.index:
        if method==comparator:
            continue
        net=merged.total[method]-merged.total[comparator]
        half=net-.5*(merged.miss[method]-merged.miss[comparator])
        output.append(dict(workers=workers,reference=method,policy=comparator,changes=len(span),
            net_min=net.min(),net_max=net.max(),net_mean=net@span/span.sum(),half_min=half.min(),
            min_at=net.idxmin(),max_at=net.idxmax(),nonpositive_us=span[net<=0].sum(),
            robust_min=min(net.min(),half.min()),requests=table.loc[method,'shots']))
    return output


def compare(stage):
    root=RESULTS/'capacity'/stage
    data=pd.read_csv(root/'outcomes.csv')
    center=data[data.deadline==63].copy()
    assert (center.wrong+center.miss==center.failed).all()
    assert (center.miss_zeros63+center.miss_ones63==center.miss).all()
    center['zero']=center.wrong+center.miss_ones63
    center['one']=center.wrong+center.miss_zeros63
    center['best']=center[['zero','one']].min(axis=1)
    span=[]
    comparisons=[]
    raw=[]
    for workers,part in center.groupby('workers'):
        count=part.experiment.nunique()
        draws={width:weights(count,width) for width in (1,2,4) if count>=width}
        comparator='region' if workers==2 else 'prefix'
        span.extend(deadline_range(root,workers,part,comparator))
        cases=part.groupby(['experiment','basis','repeat','method'])[MEASURES+['wrong','miss','busy_us','shots']].sum()
        panels={name:cases.xs(name,level='method') for name in part.method.unique()}
        policy=panels[comparator]
        for name,group in panels.items():
            assert group.index.equals(policy.index) and np.array_equal(group.shots,policy.shots)
            assert len(group)==4*count
        alternatives={'fixed_depth':['prefix','always'],'fixed_or_disagree':['prefix','always','disagreement']}
        if workers==2:
            alternatives['classical']=['prefix','always','disagreement','native','two_priors']
            alternatives['all_other']=[name for name in panels if name!=comparator]
        for name,group in panels.items():
            if name==comparator:
                continue
            gains=group-policy
            for metric in MEASURES:
                values=gains[metric].groupby(level=0).sum().to_numpy()
                stats=summarize(values,draws,len(PRIMARY) if name in PRIMARY and workers==2 else 1)
                by_repeat=gains[metric].groupby(level='repeat').sum()
                by_basis=gains[metric].groupby(level='basis').sum()
                comparisons.append(dict(workers=workers,policy=comparator,reference=name,metric=metric,
                    ordered=by_repeat[0],reversed=by_repeat[1],basis_x=by_basis['X'],basis_z=by_basis['Z'],
                    jobs=policy.shots.sum(),ours=policy[metric].sum(),baseline=group[metric].sum(),
                    net_wrong=gains.wrong.sum(),net_miss=gains.miss.sum(),net_us=gains.busy_us.sum(),**stats))
            for experiment,section in gains.groupby(level=0):
                raw.append(dict(workers=workers,policy=comparator,reference=name,experiment=experiment,**section.sum().to_dict()))
        for family,names in alternatives.items():
            for metric in MEASURES:
                target=policy[metric].groupby(level=[0,1]).sum()
                options=pd.concat([panels[name][metric].groupby(level=[0,1]).sum().rename(name) for name in names],axis=1)
                minimum=options.min(axis=1)
                delta=minimum-target
                values=delta.groupby(level=0).sum().to_numpy()
                comparisons.append(dict(workers=workers,policy=comparator,reference='oracle_'+family,metric=metric,
                    jobs=policy.shots.sum(),ours=target.sum(),baseline=minimum.sum(),**summarize(values,draws,1)))
    result=pd.DataFrame(comparisons)
    result.to_csv(root/'paired.csv',index=False)
    pd.DataFrame(raw).to_csv(root/'paired_by_experiment.csv',index=False)
    pd.DataFrame(span).to_csv(root/'continuous.csv',index=False)
    print(result.query('metric=="failed"')[[key for key in ['workers','reference','net','net_wrong','net_miss','wins','ordered','reversed','low4','high4','leave_4'] if key in result]].round(1).to_string(index=False))
    print(pd.DataFrame(span).query('workers==2')[['reference','net_min','net_max','half_min','net_mean','nonpositive_us']].round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    compare(parser.parse_args().stage)
