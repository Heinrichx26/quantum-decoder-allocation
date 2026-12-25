from experiment import np, sample_groups, read_cache, cached, save_npz, load, RESULTS, config, split
from wall_run import assemble, measure, target
from stream_trace import prepare, PROFILE, verify, WARM
from transfer import compare, subset, refine
import pandas as pd
from argparse import ArgumentParser


VARIANTS={'guarded_union':(26,4),'guarded_expand':(6,4),'interrupt_union':(31,1),'interrupt_expand':(11,1)}
DESIGN=[('pair',1),('five',2)]


def calibrate(group,stage):
    packed,size,arrays,order=prepare(group)
    begin=40000 if split(group)=='familiar' else 0
    selection=np.arange(begin,begin+WARM+300)
    raw=np.ascontiguousarray(packed[selection])
    output=np.full((len(raw),22),np.nan)
    assert not PROFILE(*size,len(raw),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,output]])
    verify(group,selection,output)
    with np.load(RESULTS/'service'/stage/'training.npz') as training:
        loss=training['losses'][(config(group)[1]-3)//2]
    return selection[WARM:],output[WARM:],loss


def controls(group,shots):
    bundle=subset(read_cache('candidates','full-15/'+group),shots,17)
    base=bundle['predictions'][1]
    result=[base]
    for include in [False,True]:
        odds=compare(bundle,0,3,alternate=include,support_only=True)[0]
        result.append(base^(odds<0))
    for count in [5,17]:
        result.append(refine(bundle,count,support=True)['pred'])
    return np.stack(result,axis=1),target(group,shots)


def run(group,stage):
    small=stage=='smoke'
    count=250 if small else 1500
    start=45000 if small else 41000
    calibration,trace,loss=calibrate(group,stage)
    assert calibration[-1]<start-12
    meta,control=assemble(group,small,VARIANTS,cycles=1,design=DESIGN,calibrated=(trace,loss))
    shots,result=measure(group,meta,control,start,count)
    truth=load(group)['truth'][shots]
    union,expanded=controls(group,shots)
    for params,rows in zip(meta,result):
        wait,initial,chosen,prediction,base,finish,final=rows.T
        admitted=initial>=0
        valid=chosen>=0
        idx=np.flatnonzero(valid)
        expected=expanded if params['method'].endswith('expand') else union
        assert np.all(wait>=0) and np.all(finish[admitted]>=wait[admitted])
        assert np.all(finish[chosen>0]<=params['deadline'])
        assert np.array_equal(expected[idx,chosen[valid].astype(int)],prediction[valid])
        assert np.array_equal(~valid,~admitted|(base>params['deadline']))
        fixed_union=union[idx,chosen[valid].astype(int)]!=truth[valid]
        fixed_expand=expanded[idx,chosen[valid].astype(int)]!=truth[valid]
        wrong=(prediction!=truth)&valid
        params.update(shots=count,first=start,miss=(~valid).sum(),wrong=wrong.sum(),failed=(~valid|wrong).sum(),
            late=((initial>0)&(chosen==0)).sum(),dropped=(~admitted).sum(),work_us=np.nansum(finish-wait),
            wait_p99=np.quantile(wait,.99),overrun=np.nansum(np.maximum(0.,finish-params['deadline'])),
            fixed_union=fixed_union.sum(),fixed_expand=fixed_expand.sum(),rescues=(fixed_union&~fixed_expand).sum(),
            harms=(fixed_expand&~fixed_union).sum(),interrupted=(final==-2).sum())
        for action in range(5):
            params['use'+str(action)]=(chosen==action).sum()
    save_npz(cached('service/'+stage+'/control',group),dict(shot=shots,truth=truth,result=result,union=union,expanded=expanded,
             settings=control[0],table=control[1],forecast=control[2],thresholds=control[3],
             calibration=calibration,trace=trace,methods=np.array([item['method'] for item in meta])))
    return meta


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    groups=sample_groups('smoke' if stage=='smoke' else 'all')
    np.random.default_rng(2289).shuffle(groups)
    rows=[]
    for index,group in enumerate(groups):
        rows.extend(run(group,stage))
        if (index+1)%10==0:
            print(index+1,group,flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(RESULTS/'service'/stage/'wall_control.csv',index=False)
    print(frame.groupby('method')[['shots','failed','wrong','miss','work_us','fixed_union','fixed_expand']].sum().round().to_string())
