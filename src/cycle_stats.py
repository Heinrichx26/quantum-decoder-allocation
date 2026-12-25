from experiment import np, RESULTS, config, read_cache, sample_groups
from queue_control import ACTIONS, costs, decisions
from argparse import ArgumentParser
import pandas as pd


def estimate(frame,methods,repetitions):
    rng=np.random.default_rng(27721)
    outputs=[]
    for (patch,basis),sets in frame.groupby(['patch','basis']):
        rounds=[]
        groups=[]
        for count,rows in sets.groupby('rounds'):
            ordered=rows.sort_values('start')
            assert (np.diff(ordered.start)==250).all()
            blocks=ordered[methods].to_numpy().reshape(-1,4,len(methods)).sum(axis=1)
            weights=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=repetitions)
            proportions=np.vstack([blocks.sum(axis=0),weights@blocks])/(len(blocks)*1000)
            assert np.all(proportions<.5)
            rounds.append(count)
            groups.append(np.log1p(-2*proportions))
        times=np.array(rounds)-np.mean(rounds)
        slope=np.tensordot(times,np.asarray(groups),axes=(0,0))/(times@times)
        outputs.append((patch,basis,int(sets.distance.iloc[0]),-np.expm1(slope)/2))
    return outputs


def statistics(stage):
    root=RESULTS/'benchmark'/'held'
    output=RESULTS/'service'/stage
    willow=pd.read_csv(root/'blocks.csv')
    transfer=pd.read_csv(RESULTS/'transfer'/'held'/'sycamore_blocks.csv')
    assert len(willow)*250==2380000 and len(transfer)*250==520000
    rows=[]
    small=stage=='smoke'
    for model,frame,methods in [('willow',willow,['bounded17','bounded5','libra','harmony','native']),
                               ('sycamore',transfer,['joint','five','tensor_network_contraction','belief_matching','base'])]:
        for window in ('complete','short'):
            selected=frame
            if model=='willow':
                if window=='short':
                    selected=frame.loc[frame['rounds']<=30]
                else:
                    valid=frame.loc[frame['rounds']==50,'patch'].unique()
                    selected=frame.loc[frame.patch.isin(valid)]
            else:
                selected=frame.loc[frame['rounds']>=3]
                if window=='short':
                    selected=selected.loc[selected['rounds']<=13]
            results=estimate(selected,methods,100 if small else 4000)
            for distance in sorted(selected.distance.unique()):
                included=[rates for patch,basis,code,rates in results if code==distance]
                mean=np.mean(included,axis=0)
                for column,method in enumerate(methods):
                    estimate_rate=mean[:,column]
                    gain=estimate_rate-mean[:,0]
                    low,high=np.quantile(gain[1:],[.025,.975])
                    lower,upper=np.quantile(estimate_rate[1:],[.025,.975])
                    rows.append(dict(chip=model,window=window,distance=distance,method=method,series=len(included),
                        cycle_error=estimate_rate[0],low=lower,high=upper,improvement=gain[0],delta_low=low,delta_high=high))
    result=pd.DataFrame(rows)
    result.to_csv(output/'cycle_error.csv',index=False)
    print(result.query('window=="complete" and method in ["bounded17","joint","libra","tensor_network_contraction"]')[['chip','distance','method','cycle_error','improvement','delta_low','delta_high']].round(6).to_string(index=False))


def timing(stage):
    records=[]
    for group in sample_groups('smoke' if stage=='smoke' else 'all'):
        data=read_cache('service/'+stage,group)
        start=int(data['calibration'])
        trace=data['trace'][start:]
        truth=data['truth'][start:]
        _,duration=costs(trace)
        answers=decisions(trace)
        for column,name in enumerate(ACTIONS):
            records.append(pd.DataFrame(dict(distance=config(group)[1],rounds=config(group)[3],method=name,
                                        us=duration[:,column],wrong=answers[:,column]!=truth)))
    frame=pd.concat(records,ignore_index=True)
    stats=frame.groupby(['distance','rounds','method']).agg(shots=('us','size'),errors=('wrong','sum'),
                mean_us=('us','mean'),p50=('us','median'),p95=('us',lambda values:values.quantile(.95)),p99=('us',lambda values:values.quantile(.99))).reset_index()
    stats['work_per_cycle']=stats.mean_us/stats['rounds']
    stats['work_over_1p1_us']=stats.work_per_cycle/1.1
    stats.to_csv(RESULTS/'service'/stage/'host_timing.csv',index=False)
    print(stats.query('distance==5 and rounds==30').round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    statistics(stage)
    timing(stage)
