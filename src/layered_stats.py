from experiment import np, config, RESULTS, sample_groups, read_cache
from service_stats import resample
from layered_budget import stages, columns, allocate, forecast, fifo, checks
from argparse import ArgumentParser
import pandas as pd


def group_results(group,stage):
    record=read_cache('service/'+stage+'/layered',group)
    start=int(record['calibration'])
    truth=record['truth'][start:]
    assert record['shot'][start-1]<record['shot'][start]
    options=stages(record)
    independent=columns(record,options)
    results=[]
    times={}
    metadata=dict(group=group,distance=config(group)[1],patch=config(group)[0],rounds=config(group)[3],
                  shots=len(truth),triggers=np.isfinite(record['elapsed'][start:,4]).sum())
    for name,(durations,answers) in options.items():
        times[name]=durations[start:,-1]
        wrong=answers[start:,-1]!=truth
        results.append(dict(**metadata,method=name,load='isolated',policy='complete',failed=wrong.sum(),wrong=wrong.sum(),
                            miss=0,work_sec=times[name].sum()/1e6))
        forecast_us=forecast(durations,start)
        for anchor in ('five','full','layer100'):
            calibration=options[anchor][0][:start,-1]
            period=calibration.mean()
            deadline=np.quantile(calibration,.99)
            for guarded in [False,True]:
                log=fifo(durations[start:],answers[start:],forecast_us,deadline,period,guarded)
                predicted,work,wait,response=log.T
                miss=predicted<0
                wrong=(~miss)&(predicted!=truth)
                assert (response<=deadline+1e-7).all() and (wait>=0).all()
                assert np.all(work<=times[name]) and np.all((wait<deadline)|(work==0))
                results.append(dict(**metadata,method=name,load=anchor,policy='median' if guarded else 'prefix',
                            period=period,deadline=deadline,failed=wrong.sum()+miss.sum(),wrong=wrong.sum(),
                            miss=miss.sum(),work_sec=work.sum()/1e6))
    return results,independent,times


def summarize(frame,group_order,totals,reps):
    work,errors=map(np.stack,zip(*totals))
    out=[]
    plans=[]
    detail=[]
    for (anchor,policy),part in frame.groupby(['load','policy']):
        grouped=part.set_index(['method','group']).sort_index()
        for label,distance in [('all',None),('distance_3',3),('distance_5',5),('distance_7',7)]:
            active=np.array([distance is None or config(group)[1]==distance for group in group_order])
            groups=group_order[active]
            def rows(method):
                return grouped.loc[method].loc[groups]
            comparisons=[(key,other) for key in ('five','full') for other in ('layer100','layer51','layer17','layer4','fast')]
            gains=np.column_stack([(rows(other).failed-rows(key).failed).to_numpy() for key,other in comparisons])
            draws=resample(gains,rows('fast').distance.to_numpy(),reps)
            tail=.025/len(comparisons)
            lower,upper,adjusted_low,adjusted_high=np.quantile(draws,[.025,.975,tail,1-tail],axis=0)
            for index,(key,other) in enumerate(comparisons):
                ours,reference=rows(key),rows(other)
                used=ours.work_sec.sum()
                alternative=reference.work_sec.sum()
                delta=reference.failed-ours.failed
                leave=delta.sum()-delta.groupby(ours.patch).sum()
                out.append(dict(scope=label,load=anchor,policy=policy,method=key,reference=other,
                    shots=ours.shots.sum(),errors=ours.failed.sum(),baseline=reference.failed.sum(),
                    miss=ours.miss.sum(),ref_miss=reference.miss.sum(),net=delta.sum(),low=lower[index],high=upper[index],
                    family_low=adjusted_low[index],family_high=adjusted_high[index],groups=len(ours),wins=(delta>0).sum(),
                    work_sec=used,ref_sec=alternative,speedup=alternative/used,
                    min_net_leave_patch=min(leave) if len(leave)>1 else np.nan))
            if anchor!='isolated':
                continue
            assert np.array_equal(errors[active,-1],rows('layer100').failed)
            assert np.allclose(work[active,-1],rows('layer100').work_sec)
            for key in ('five','full'):
                ours=rows(key)
                limit=ours.work_sec.sum()
                result,mixtures=allocate(work[active],errors[active],limit)
                ideal=errors[active].min(axis=1).sum()
                plans.append(dict(scope=label,method=key,shots=ours.shots.sum(),budget_sec=limit,errors=ours.failed.sum(),
                    net=result['expected_errors']-ours.failed.sum(),unconstrained_errors=ideal,**result))
                for position,group in enumerate(groups):
                    for action in np.flatnonzero(mixtures[position]>1e-8):
                        detail.append(dict(scope=label,method=key,group=group,baseline='fast' if not action else 'layer'+str(action+3),
                            share=mixtures[position,action],work_sec=work[active][position,action],errors=errors[active][position,action]))
    return pd.DataFrame(out),pd.DataFrame(plans),pd.DataFrame(detail)


def run(stage):
    checks()
    groups=np.array(sample_groups('smoke' if stage=='smoke' else 'all'))
    data=[group_results(group,stage) for group in groups]
    frame=pd.DataFrame([entry for rows,choice,duration in data for entry in rows])
    all_rows=frame.query('load=="isolated"')
    assert (frame.failed==frame.wrong+frame.miss).all()
    timing=[]
    for name,rows in all_rows.groupby('method'):
        times=np.concatenate([item[2][name] for item in data])
        timing.append(dict(method=name,shots=len(times),triggers=rows.triggers.sum() if name.startswith('layer') else 0,
                  errors=rows.wrong.sum(),mean_us=times.mean(),p50=np.median(times),p95=np.quantile(times,.95),
                  p99=np.quantile(times,.99),p999=np.quantile(times,.999)))
    table=pd.DataFrame(timing)
    summary,frontier,detail=summarize(frame,groups,[item[1] for item in data],200 if stage=='smoke' else 10000)
    home=RESULTS/'service'/stage
    for suffix,output in [('groups',frame),('times',table),('intervals',summary),('frontier',frontier),('weights',detail)]:
        output.to_csv(home/('layered_'+suffix+'.csv'),index=False)
    print(table.round(1).to_string(index=False))
    print(frontier.query('scope=="all"').round(2).to_string(index=False))
    print(summary.query('scope=="all" and reference=="layer100"')[['load','policy','method','net','low','high','miss','ref_miss','speedup']].round(1).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
