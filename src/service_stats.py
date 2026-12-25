from experiment import np, RESULTS, sample_groups, config, read_cache
from queue_control import costs, decisions, ACTIONS
from argparse import ArgumentParser
import pandas as pd


def contrasts(name):
    if name=='replay':
        return [('protected',key) for key in ('no_load','plan','guarded','slack','no_reserve','no_checkpoint','static_guard','no_queue')]
    if name=='wall':
        return [('interrupt',key) for key in ('fast','pair','five','slack','guarded','no_load','protected')]
    return [('interrupt_expand','interrupt_union'),('guarded_expand','guarded_union'),
            ('interrupt_expand','guarded_expand'),('interrupt_union','guarded_union')]


def resample(delta,distances,reps):
    rng=np.random.default_rng(7189)
    distribution=np.zeros((reps,delta.shape[1]))
    for distance in np.unique(distances):
        part=delta[distances==distance]
        weights=rng.multinomial(len(part),np.full(len(part),1/len(part)),size=reps)
        distribution+=weights.astype(float)@part
    return distribution


def measures(combined,scope,name,reps):
    keys=['group','method']
    fields=['failed','miss','wrong','shots','work_us']
    if name=='control':
        fields+=['fixed_expand','fixed_union','rescues','harms']
    totals=combined.groupby(keys)[fields].sum()
    profiles=combined.groupby('group').first()
    unique=profiles.shots.sum()
    assert combined.groupby('group').shots.nunique().max()==1
    distance=profiles.distance.to_numpy()
    patch=np.array([config(group)[0] for group in profiles.index])
    pairs=contrasts(name)
    results=[]
    differences=[]
    def record(test,ref,method,reference,mode):
        assert test.index.equals(ref.index) and test.index.equals(profiles.index)
        assert (test.shots==ref.shots).all()
        delta=(ref.failed-test.failed).to_numpy()
        differences.append(delta)
        kept=delta.sum()-pd.Series(delta).groupby(patch).sum()
        leave=min(kept) if len(kept)>1 else np.nan
        results.append(dict(suite=name,scope=scope,mode=mode,method=method,reference=reference,
            groups=len(delta),patches=len(kept),unique_shots=unique,requests=test.shots.sum(),
            failed=test.failed.sum(),baseline=ref.failed.sum(),net=delta.sum(),wins=(delta>0).sum(),
            ties=(delta==0).sum(),miss=test.miss.sum(),ref_miss=ref.miss.sum(),wrong=test.wrong.sum(),
            ref_wrong=ref.wrong.sum(),work_sec=test.work_us.sum()/1e6,ref_sec=ref.work_us.sum()/1e6,
            min_net_leave_patch=leave))
    for method,reference in pairs:
        record(totals.xs(method,level='method'),totals.xs(reference,level='method'),method,reference,'served')
    if name=='control':
        for method in sorted(combined.method.unique()):
            chosen=totals.xs(method,level='method')
            assert (chosen.fixed_union-chosen.fixed_expand==chosen.rescues-chosen.harms).all()
            fixed=chosen.assign(work_us=np.nan)
            expanded=fixed.assign(failed=fixed.fixed_expand+fixed.miss,wrong=fixed.fixed_expand)
            union=fixed.assign(failed=fixed.fixed_union+fixed.miss,wrong=fixed.fixed_union)
            record(expanded,union,'expand','union','fixed_'+method)
            results[-1].update(rescues=chosen.rescues.sum(),harms=chosen.harms.sum(),work_sec=np.nan,ref_sec=np.nan)
    sample=resample(np.column_stack(differences),distance,reps)
    tail=.025/len(results)
    frame=pd.DataFrame(results)
    frame[['low','high','family_low','family_high']]=np.quantile(sample,[.025,.975,tail,1-tail],axis=0).T
    frame['net_per_million']=frame.net/frame.requests*1e6
    return frame


def summarize(home,name,reps):
    if name=='replay':
        queue=pd.read_csv(home/'queue.csv')
        reserve=pd.read_csv(home/'reserve.csv')
        rows=pd.concat([queue,reserve],ignore_index=True).rename(columns={'cpu_us':'work_us'})
    else:
        rows=pd.read_csv(home/('wall_control.csv' if name=='control' else 'wall.csv'))
    assert (rows.failed==rows.wrong+rows.miss).all()
    fields=[field for field in ['group','rate','batch','window','repeat'] if field in rows]
    assert not rows.duplicated(fields+['method']).any()
    batches=rows.groupby(fields)
    assert batches.size().min()==rows.method.nunique() and batches[['period','deadline','shots']].nunique().max().max()==1
    scopes={'all':rows}
    for column in ['distance','rate','batch','window','repeat']:
        if column in rows:
            for value,part in rows.groupby(column):
                scopes[column+'_'+str(value)]=part
    return pd.concat([measures(part,key,name,reps) for key,part in scopes.items()],ignore_index=True)


def paired_time(stage,reps):
    summaries=[]
    methods=[]
    for group in sample_groups('smoke' if stage=='smoke' else 'all'):
        data=read_cache('service/'+stage,group)
        start=int(data['calibration'])
        trace=data['trace'][start:]
        duration=costs(trace)[1]
        wrong=decisions(trace)!=data['truth'][start:,None]
        summaries.append(dict(group=group,distance=config(group)[1],shots=len(trace),
            **{key:wrong[:,column].sum() for column,key in enumerate(ACTIONS)}))
        methods.append(duration)
    grouped=pd.DataFrame(summaries)
    output=[]
    for label,frame in [('all',grouped)]+[('distance_'+str(key),part) for key,part in grouped.groupby('distance')]:
        durations=np.concatenate([methods[index] for index in frame.index])
        for key,reference in [('five','union'),('full','union'),('five','full'),('five','fast')]:
            delta=(frame[reference]-frame[key]).to_numpy()
            low,high=np.quantile(resample(delta[:,None],frame.distance.to_numpy(),reps),[.025,.975])
            chosen=durations[:,ACTIONS.index(key)]
            base=durations[:,ACTIONS.index(reference)]
            output.append(dict(scope=label,method=key,reference=reference,shots=len(chosen),wrong=frame[key].sum(),
                baseline=frame[reference].sum(),net=delta.sum(),low=low,high=high,mean_us=chosen.mean(),ref_mean_us=base.mean(),
                p99_us=np.quantile(chosen,.99),ref_p99_us=np.quantile(base,.99),speedup=base.mean()/chosen.mean()))
    return pd.DataFrame(output)


def run(stage):
    home=RESULTS/'service'/stage
    reps=200 if stage=='smoke' else 10000
    timing=paired_time(stage,reps)
    print(timing.query('scope=="all"').round(2).to_string(index=False))
    timing.to_csv(home/'paired_time.csv',index=False)
    frame=pd.concat([summarize(home,name,reps) for name in ['replay','wall','control']],ignore_index=True)
    frame.to_csv(home/'clustered.csv',index=False)
    print(frame.query('scope=="all"')[['suite','mode','method','reference','requests','net','low','high','miss','ref_miss','min_net_leave_patch']].round(1).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
