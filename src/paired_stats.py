from experiment import np, RESULTS
from evaluate import BLOCK, BUDGETS
import pandas as pd
import argparse


def comparisons():
    for name,count in [('bounded5',5),('bounded17',17)]:
        for key in ['native','vote'+str(count),'best'+str(count),'sum'+str(count),'best51','sum51','layer4_51',
                    'harmony','libra','mass'+str(count),'seed','alt_only','wide' if count==17 else 'narrow']:
            yield name,key
    for key in ['best_region','closed','no_alt']:
        yield 'bounded5',key
    yield 'best_region','best5'
    yield 'bounded17','bounded5'
    for budget in BUDGETS:
        for unit in ('calls','time'):
            name=unit+'_index'+str(budget)
            for key in ('uncertainty','myopic','conflict','random'):
                yield name,unit+'_'+key+str(budget)
            for key in ('libra','harmony','bounded5','bounded17','alt_only'):
                yield name,key
    for key in ('mass5','mass17','bounded5','bounded17'):
        yield key,'agree'


def analyze(frame,stride,reps,seed):
    rng=np.random.default_rng(seed)
    pairs=list(comparisons())
    samples={}
    totals={}
    for group,rows in frame.groupby('group'):
        ordered=rows.sort_values('start')
        assert np.all(np.diff(ordered.start)==BLOCK) and len(ordered)%stride==0
        gains=np.column_stack([ordered['agree_'+name] if other=='agree' else ordered[other]-ordered[name] for name,other in pairs])
        grouped=gains.reshape(-1,stride,len(pairs)).sum(axis=1)
        draws=rng.integers(len(grouped),size=(reps,len(grouped)))
        weights=np.zeros((reps,len(grouped)),dtype=np.float64)
        np.add.at(weights,(np.arange(reps)[:,None],draws),1.)
        samples[group]=weights@grouped
        totals[group]=grouped.sum(axis=0)
    summary=[]
    sets={'pooled':frame}
    for field in ['part','distance','patch','rounds']:
        sets.update({field+'_'+str(key):rows for key,rows in frame.groupby(field)})
    for scope,part in sets.items():
        group_names=part.group.unique()
        gains=sum(totals[key] for key in group_names)
        intervals=np.quantile(sum(samples[key] for key in group_names),[.025,.975],axis=0)
        counts=part.sum(numeric_only=True)
        size=len(part)*BLOCK
        for index,(name,other) in enumerate(pairs):
            net=gains[index]
            if other!='agree':
                assert net==counts[other]-counts[name]
            lower,upper=intervals[:,index]
            summary.append(dict(scope=scope,block=stride*BLOCK,method=name,reference=other,shots=size,
                errors=counts[name] if other!='agree' else None,baseline=counts[other] if other!='agree' else None,
                net=net,low=lower,high=upper,net_per_million=net*1e6/size,
                low_per_million=lower*1e6/size,high_per_million=upper*1e6/size))
    return pd.DataFrame(summary)


def patch_summary(frame):
    entries=[]
    for method,other in comparisons():
        if other=='agree':
            continue
        totals=frame.groupby('patch')[[method,other,'shots']].sum()
        net=totals[other]-totals[method]
        leave=(net.sum()-net)/(totals.shots.sum()-totals.shots)
        entries.append(dict(method=method,reference=other,patches=len(net),wins=(net>0).sum(),ties=(net==0).sum(),
                            macro_delta=(net/totals.shots).mean(),worst_leave_one_out=leave.min(),best_leave_one_out=leave.max()))
    return pd.DataFrame(entries)


def report(stage):
    path=RESULTS/'benchmark'/stage
    frame=pd.read_csv(path/'blocks.csv')
    groups=pd.read_csv(path/'groups.csv')
    assert len(frame)*BLOCK==groups.shots.sum()
    assert np.array_equal(frame[groups.columns[7:]].sum().to_numpy(),groups.iloc[:,7:].sum().to_numpy())
    reps={'smoke':100,'validation':1000,'held':4000}[stage]
    report=pd.concat([analyze(frame,stride,reps,5387+stride) for stride in (1,4)])
    report.to_csv(path/'intervals.csv',index=False)
    patch_summary(groups).to_csv(path/'patches.csv',index=False)
    print(report.query('scope=="pooled" and block==250 and method in ["bounded5","bounded17","calls_index3"] and reference in ["libra","harmony","best_region","best5","best17","agree","calls_myopic3","calls_uncertainty3"]')[['method','reference','net','low','high']].round(1).to_string(index=False))
    if stage=='held':
        paired=pd.read_csv(path/'paired.csv')
        assert (paired.rescues-paired.harms==paired.including_fallback-paired.comparison_errors).all()
        fields=['shots','unresolved','valid_errors','valid_comparison','including_fallback','comparison_errors','rescues','harms','native_all_errors']
        paired.groupby(['method','comparison'])[fields].sum().to_csv(path/'paired_totals.csv')
        totals=paired.query('comparison=="bounded17"').groupby('method').shots.sum().to_dict()
        assert totals==dict(forest=84000,gari=84000,lsd=84000,relay=56000,hamld=20656)
        diagnostics=pd.read_csv(path/'subsets.csv')
        assert (diagnostics.rescue-diagnostics.harm==diagnostics.baseline-diagnostics.errors).all()
        diagnostics.groupby(['kind','count','subset','reference'])[['shots','rescue','harm','baseline','errors','two_classes','fallback','exhausted','total_us','trellis_us']].sum().to_csv(path/'mechanisms.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','validation','held'])
    report(parser.parse_args().stage)
