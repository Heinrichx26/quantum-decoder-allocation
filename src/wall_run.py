from experiment import np, read_cache, cached, sample_groups, split, config, RESULTS, load, save_npz
from stream_trace import LIB, prepare, ctypes, zlib
from queue_control import costs, plan
from reserve import calibration
from argparse import ArgumentParser
import pandas as pd


WALL=LIB.wall_stream
WALL.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*15
MODES={'fast':(0,1),'pair':(2,1),'five':(3,1),'slack':(6,3),'guarded':(6,4),
       'no_load':(6,1),'protected':(9,1),'interrupt':(10,1)}


def target(group,indices):
    with np.load(cached('evidence',group)) as evidence:
        base=evidence['base'][indices]
    ratios=[]
    with np.load(cached('refine',group)) as mass,np.load(cached('contraction/held',group)) as saved:
        local=np.searchsorted(saved['indices'],indices)
        assert np.array_equal(indices,saved['indices'][local])
        ratios.extend([mass[key][indices] for key in ['seed','alt_only']])
        for key,backup in [('joint','narrow'),('deep','wide')]:
            odds=saved[key][local]
            ratios.append(np.where(np.isnan(odds),mass[backup][indices],odds))
    return np.column_stack([base]+[base^(values<0) for values in ratios])


def assemble(group,small,modes=MODES,cycles=None,design=None,calibrated=None):
    folder='service/'+('smoke' if small else 'held')
    if calibrated is None:
        profile=read_cache(folder,group)
        cal=profile['trace'][:int(profile['calibration'])]
        lookup=read_cache(folder+'/lookup',group)
    else:
        cal,loss=calibrated
        lookup={}
    _,cost=costs(cal)
    experiments=[]
    meta=[]
    trials=1 if small else (cycles or 3)
    rng=np.random.default_rng(zlib.crc32(group.encode())+129)
    for repeat in range(trials):
        patterns=design or [(rate,batch) for rate in ('pair','five') for batch in (1,2)]
        interventions=[(rate,batch,method) for rate,batch in patterns for method in modes]
        rng.shuffle(interventions)
        for rate,batch,method in interventions:
            period=cost[:,2 if rate=='pair' else 3].mean()
            deadline=np.quantile(cost[:,3],.99)
            reserve,thresholds,forecast=calibration(cal,period,deadline,batch)
            policy,idx=modes[method]
            config_row=[policy,batch,period,deadline,reserve[0],reserve[-1]]
            key=rate+'_five_'+str(batch)+'_lookup'
            if key not in lookup:
                _,lookup[key],residual=plan(cal,loss,period,deadline,batch)
                if not np.isfinite(residual).all() or max(residual)>1e-6:
                    raise ArithmeticError((group,key,residual))
            table=lookup[key][idx]
            experiments.append((config_row,np.resize(table,(130,4))))
            meta.append(dict(group=group,patch=config(group)[0],distance=config(group)[1],rounds=config(group)[3],
                part=split(group),rate=rate,batch=batch,period=period,deadline=deadline,method=method,repeat=repeat))
    setup,tables=zip(*experiments)
    return meta,[np.ascontiguousarray(setup,np.float64),np.ascontiguousarray(tables,np.int32),
            np.ascontiguousarray(forecast,np.float64),np.ascontiguousarray(thresholds,np.float64)]


def measure(group,meta,control,start,count):
    packed,size,arrays,order=prepare(group)
    indices=np.arange(start,start+count)
    raw=np.ascontiguousarray(packed[start-12:start+count])
    result=np.full((len(meta),count,7),np.nan)
    assert not WALL(*size,count,raw.shape[1],len(meta),*[item.ctypes.data for item in [*arrays,raw,*control,result]])
    return indices,result


def bench(group,small):
    meta,control=assemble(group,small)
    count=60 if small else 750
    start=43000
    indices,result=measure(group,meta,control,start,count)
    truth=load(group)['truth'][indices]
    expected=target(group,indices)
    for params,rows in zip(meta,result):
        wait,initial,chosen,prediction,base,finish,final=rows.T
        expired=chosen<0
        admitted=initial>=0
        valid=~expired
        assert np.array_equal(expected[np.flatnonzero(valid),chosen[valid].astype(int)],prediction[valid])
        assert np.array_equal(expired,~admitted|(base>params['deadline']))
        wrong=valid&(prediction!=truth)
        assert np.all(wait>=0) and np.all(finish[admitted]>=wait[admitted])
        params.update(shots=count,first=start,miss=expired.sum(),wrong=wrong.sum(),failed=(expired|wrong).sum(),
            early=((initial>0)&(chosen==0)).sum(),dropped=(~admitted).sum(),work_us=np.nansum(finish-wait),
            wait_p99=np.quantile(wait,.99),overrun=np.nansum(np.maximum(0.,finish-params['deadline'])))
        params['busy']=params['work_us']/(params['period']*(count-params['batch'])+np.nan_to_num(finish[-1],nan=wait[-1]))
    folder='service/'+('smoke' if small else 'held')+'/wall'
    save_npz(cached(folder,group),dict(shot=indices,truth=truth,result=result,table=control[1],settings=control[0],
        forecast=control[2],thresholds=control[3],methods=np.array([item['method'] for item in meta])))
    print(group,int(np.sum([row['failed'] for row in meta])),flush=True)
    return meta


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    small=stage=='smoke'
    groups=sample_groups('smoke' if small else 'all')
    if not small:
        groups=[group for group in groups if config(group)[0] in ('d3_at_q4_5','d5_at_q4_7','d7_at_q6_7')]
    np.random.default_rng(825).shuffle(groups)
    rows=[]
    for group in groups:
        rows.extend(bench(group,small))
        frame=pd.DataFrame(rows)
        frame.to_csv(RESULTS/'service'/stage/'wall.csv',index=False)
    print(frame.groupby('method')[['shots','failed','miss','wrong','early','dropped','work_us']].sum().round().to_string())
