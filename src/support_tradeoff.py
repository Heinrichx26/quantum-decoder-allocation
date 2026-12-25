from experiment import RESULTS, np
from argparse import ArgumentParser
import pandas as pd


def compare_costs(stage):
    path=RESULTS/'benchmark'/stage
    blocks=pd.read_csv(path/'support_blocks.csv')
    timings=pd.read_csv(path/'support_timing.csv')
    assert not timings.duplicated(['group','method','trial']).any()
    assert (timings.groupby(['group','method']).errors.nunique()==1).all()
    assert (timings.groupby('group')[['shots','first']].nunique()==1).all().all()
    methods=['union5','bounded5','union17','bounded17']
    table=blocks.pivot(index=['group','distance','part','start','shots'],columns='count',values=['union','induced'])
    table.columns=[key.replace('induced','bounded')+str(number) for key,number in table.columns]
    table=table.reset_index()
    assert not table.isna().any().any()
    rng=np.random.default_rng(7357)
    samples={}
    for group,rows in table.groupby('group'):
        values=rows.sort_values('start')[methods].to_numpy()
        indices=rng.integers(len(values),size=(100 if stage=='smoke' else 4000,len(values)))
        samples[group]=values[indices].sum(axis=1)
    scopes={'pooled':table}
    scopes.update({f'distance_{distance}':part for distance,part in table.groupby('distance')})
    results=[]
    for scope,part in scopes.items():
        bootstrap=sum(samples[group] for group in part.group.unique())
        timed=timings[timings.group.isin(part.group.unique())]
        batches=timed.pivot(index=['group','trial'],columns='method',values='batch_us')
        tails=timed.pivot(index=['group','trial'],columns='method',values='kernel_p99')
        assert not batches.isna().any().any() and not tails.isna().any().any()
        one_trial=timed[timed.trial==0].groupby('method')[['shots','errors']].sum()
        for base,name in [('union17','bounded5'),('union5','bounded5'),('union17','bounded17'),('bounded5','bounded17')]:
            gains=bootstrap[:,methods.index(base)]-bootstrap[:,methods.index(name)]
            lower,upper=np.quantile(gains,[.025,.975])
            results.append(dict(scope=scope,reference=base,method=name,shots=part.shots.sum(),
                baseline=part[base].sum(),errors=part[name].sum(),net=(part[base]-part[name]).sum(),
                low=lower if stage!='smoke' else None,high=upper if stage!='smoke' else None,
                timed_shots=one_trial.loc[name,'shots'],timed_baseline=one_trial.loc[base,'errors'],
                timed_errors=one_trial.loc[name,'errors'],batches=len(batches),faster=(batches[base]>batches[name]).sum(),
                base_us=batches[base].mean(),mean_us=batches[name].mean(),speedup=batches[base].mean()/batches[name].mean(),
                mean_base_p99_us=tails[base].mean(),mean_p99_us=tails[name].mean()))
    return pd.DataFrame(results)


if __name__=='__main__':
    arguments=ArgumentParser()
    arguments.add_argument('stage',choices=['smoke','held'])
    stage=arguments.parse_args().stage
    result=compare_costs(stage)
    result.to_csv(RESULTS/'benchmark'/stage/'support_tradeoff.csv',index=False)
    print(result.loc[(result.scope=='pooled')|((result.reference=='union17')&(result.method=='bounded5'))].round(3).to_string(index=False))
