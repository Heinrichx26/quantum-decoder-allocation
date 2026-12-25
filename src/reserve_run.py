from experiment import np, read_cache, sample_groups, config, RESULTS, cached, save_npz
from queue_control import costs, decisions, classify
from reserve import protect, calibration, OPTIONS, envelope
from service_run import settings, outcome
from argparse import ArgumentParser
import pandas as pd


def check():
    rng=np.random.default_rng(24700)
    for batch in (1,2):
        for size in (10,50):
            for period in (2.,5.,10.):
                sample=rng.uniform(1.,8.,size)
                required=envelope(sample,period,batch)
                times=np.arange(size)//batch*batch*period
                for first in range(size):
                    need=np.cumsum(sample[first+1:])-(times[first+1:]-times[first])
                    assert required[first%batch]+1e-8>=need.max(initial=0.)


def analyze(stage,group):
    record=read_cache('service/'+stage,group)
    saved=read_cache('service/'+stage+'/lookup',group)
    count=int(record['calibration'])
    cal=record['trace'][:count]
    trial=record['trace'][count:]
    answers=decisions(trial)
    truth=record['truth'][count:]
    primary,times=costs(trial)
    fields=[]
    logs={}
    for rate,window,batch,period,deadline in settings(cal):
        key=rate+'_'+window+'_'+str(batch)
        table=saved[key+'_lookup']
        reserve,thresholds,forecast=calibration(cal,period,deadline,batch)
        assert np.array_equal(thresholds,saved[key+'_thresholds'])
        states,_=classify(trial[:,12],thresholds)
        for index,name in enumerate(OPTIONS):
            log=protect(primary,times,states,table,period,deadline,batch,reserve,forecast,index)
            metrics,failure=outcome(log,answers,truth,period,batch,deadline)
            fields.append(dict(group=group,distance=config(group)[1],rate=rate,window=window,batch=batch,method=name,
                        period=period,deadline=deadline,mean_reserve=reserve.mean(),**metrics))
            if not index:
                logs[key]=np.packbits(failure)
    save_npz(cached('service/'+stage+'/reserve',group),logs)
    return fields


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    check()
    work=sample_groups('smoke' if stage=='smoke' else 'all')
    path=RESULTS/'service'/stage
    new=pd.DataFrame([row for group in work for row in analyze(stage,group)])
    new.to_csv(path/'reserve.csv',index=False)
    old=pd.read_csv(path/'queue.csv')
    both=pd.concat([old,new],ignore_index=True)
    print(both.groupby('method')[['failed','wrong','miss','wasted_us','cpu_us']].sum().round().to_string())
