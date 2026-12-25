from experiment import np, sample_groups, config, read_cache, RESULTS, save_npz, cached, split
from queue_control import ACTIONS, POLICIES, costs, decisions, classify, training, plan, serve
from argparse import ArgumentParser
import pandas as pd


RATES=('seed','pair','five','full')
WINDOWS=('five','full')


def settings(trace):
    _,durations=costs(trace)
    for rate in RATES:
        period=durations[:,ACTIONS.index(rate)].mean()
        for window in WINDOWS:
            deadline=np.quantile(durations[:,ACTIONS.index(window)],.99)
            for batch in (1,2):
                yield rate,window,batch,period,deadline


def outcome(log,answers,truth,period,batch,deadline):
    issued,chosen=log[:,:2].astype(int).T
    expired=chosen<0
    wrong=~expired&(answers[np.arange(len(log)),np.maximum(chosen,0)]!=truth)
    wait,cost,latency,wasted=log[:,2:].T
    assert np.all((wasted>=0)&(wasted<=cost)) and np.all(latency<=deadline)
    assert np.all((issued==chosen)|(chosen==0)|expired)
    failure=wrong|expired
    aggregate=dict(shots=len(log),miss=expired.sum(),wrong=wrong.sum(),failed=failure.sum(),dropped=(issued<0).sum(),
        saved=((chosen==0)&(issued>0)).sum(),cpu_us=cost.sum(),wasted_us=wasted.sum(),
        mean_us=cost.mean(),response_p99=np.quantile(latency,.99),queue_p99=np.quantile(wait,.99),
        busy=cost.sum()/max(period*len(log),period*(len(log)-batch)+wait[-1]+cost[-1]),
        offered_per_second=1e6/period,success_per_second=(1-failure.mean())*1e6/period)
    assert abs(aggregate['failed']-aggregate['miss']-aggregate['wrong'])==0
    for index,name in enumerate(ACTIONS):
        aggregate['use_'+name]=(issued==index).sum()
    return aggregate,failure


def checks():
    zero=np.zeros((1,65,4),np.int32)
    test=np.array([3.,1.,2.,1.,2.])
    latencies=np.array([28.,1.,10.,12.,2.])
    log=serve(test,np.column_stack([test,latencies]),np.zeros(5,np.int32),zero,10.,10.,1,1)
    assert np.array_equal(log[:,1],[0,-1,0,0,-1])
    assert np.array_equal(log[:,2],[0.,18.,8.,8.,10.])
    assert np.array_equal(log[:,3],[28.,0.,10.,12.,0.])


def analyze(stage,group,loss):
    record=read_cache('service/'+stage,group)
    count=int(record['calibration'])
    cal=record['trace'][:count]
    trial=record['trace'][count:]
    truth=record['truth'][count:]
    assert record['shot'][count-1]<record['shot'][count]
    base,times=costs(trial)
    answers=decisions(trial)
    patch,distance,basis,rounds=config(group)
    details=dict(group=group,patch=patch,distance=distance,basis=basis,rounds=rounds,part=split(group))
    results=[]
    saved={}
    for rate,window,batch,period,deadline in settings(cal):
        thresholds,lookup,residual=plan(cal,loss,period,deadline,batch)
        assert np.isfinite(residual).all()
        key=rate+'_'+window+'_'+str(batch)
        saved[key+'_lookup']=lookup
        saved[key+'_thresholds']=thresholds
        levels,_=classify(trial[:,12],thresholds)
        failures=[]
        for policy,name in enumerate(POLICIES):
            log=serve(base,times,levels,lookup,period,deadline,batch,policy)
            metrics,failure=outcome(log,answers,truth,period,batch,deadline)
            failures.append(failure)
            results.append(dict(**details,rate=rate,window=window,batch=batch,period=period,deadline=deadline,
                method=name,**metrics,residual=max(residual)))
        saved[key+'_failure']=np.packbits(np.array(failures),axis=1)
    save_npz(cached('service/'+stage+'/lookup',group),saved)
    return results


def run(stage):
    small=stage=='smoke'
    checks()
    losses,sizes=training(small)
    path=RESULTS/'service'/stage
    save_npz(path/'training.npz',dict(losses=losses,sizes=sizes))
    rows=[]
    for group in sample_groups('smoke' if small else 'all'):
        rows.extend(analyze(stage,group,losses[(config(group)[1]-3)//2]))
    frame=pd.DataFrame(rows)
    assert np.all(frame.busy<=1.000001)
    frame.to_csv(path/'queue.csv',index=False)
    print('max residual',frame.residual.max())
    print(frame.groupby(['window','rate','method']).failed.sum().unstack().to_string())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
