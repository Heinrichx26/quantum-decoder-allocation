from experiment import np, sample_groups, RESULTS, config, load, cached, save_npz
from stream_trace import prepare, ctypes, LIB, zlib
from layered_run import LAYER, verify
from reserve import envelope
from wall_run import target
from service_stats import resample
from argparse import ArgumentParser
import pandas as pd


CONTEST=LIB.contest
CONTEST.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*12
MODES={'fast':0,'layer4':104,'layer17':117,'layer100':200,'five':5}


def settings(profile,stages,order):
    period=profile[:,2].mean()
    deadline=np.quantile(profile[:,2],.99)
    reserve=envelope(profile[:,7],period,1)[0]
    first=np.quantile(profile[:,0],.99)
    watch=np.quantile(stages[:,0,0],.99)
    extension=np.median((profile[:,2]-profile[:,0])/np.maximum(profile[:,0],.1))
    ratios=np.diff(stages[:,:,0],axis=1)/(np.maximum(stages[:,:-1,0],.1)/np.arange(1,100))
    step=np.nanmedian(ratios)
    assert min(first,watch,extension,step,period,deadline)>0.
    controls=[]
    for key in order:
        size=MODES[key]
        threshold,forecast=(watch,step) if size>=100 else (first,extension)
        controls.append((size,period,deadline,threshold,forecast,reserve))
    return np.ascontiguousarray(controls,np.float64)


def profile_group(size,arrays,raw):
    values=np.full((len(raw),12),np.nan)
    progress=np.full((len(raw),100,3),np.nan)
    status=LAYER(*size,len(raw),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,values,progress]])
    if status:
        raise RuntimeError('layer profile')
    return values,progress


def run(group,stage):
    small=stage=='smoke'
    count=100 if small else 1000
    begin=45500 if small else 46000
    warm=24
    packed,size,arrays,owners=prepare(group,100)
    calibration=np.arange(40700-warm,40900)
    cal,steps=profile_group(size,arrays,np.ascontiguousarray(packed[calibration]))
    order=np.random.default_rng(8344+zlib.crc32(group.encode())).permutation(list(MODES))
    control=settings(cal[warm:],steps[warm:],order)
    raw=np.ascontiguousarray(packed[begin-warm:begin+count])
    rows=np.full((len(order),count,6),np.nan)
    status=CONTEST(*size,count,raw.shape[1],len(order),*[item.ctypes.data for item in [*arrays,raw,control,rows]])
    if status:
        raise RuntimeError(group)
    verify(group,calibration,cal,steps)
    shots=np.arange(begin,begin+count)
    truth=load(group)['truth'][shots]
    expected=target(group,shots)
    reference,progress=profile_group(size,arrays,raw[warm:])
    trigger=verify(group,shots,reference,progress)
    scores=progress[:,:,2]
    votes=progress[:,:,1]
    output=[]
    for key,setting,trace in zip(order,control,rows):
        mode,period,deadline,threshold,forecast,reserve=setting
        wait,predicted,attempt,accepted,release,finish=trace.T
        valid=predicted>=0
        base=valid&(accepted==0)
        assert np.all(np.isfinite(trace)) and (wait>=0).all() and (finish>=wait).all()
        assert (wait[1:]+1e-6>=finish[:-1]-period).all()
        assert (release<=deadline).all() and (release<=finish).all() and (accepted<=attempt).all()
        assert np.array_equal(predicted[base],expected[base,0])
        if mode>=100:
            assert np.all(attempt<=mode-100) and np.all(trigger[attempt>4])
            selected=valid&~base
            clipped=np.where(np.arange(100)[None,:]<accepted[selected,None],scores[selected],np.inf)
            choice=np.argmin(clipped,axis=1)
            assert np.array_equal(predicted[selected],votes[np.flatnonzero(selected),choice])
        else:
            assert np.all(np.isin(accepted,[0,1,5]))
            assert np.array_equal(predicted[accepted==1],expected[accepted==1,0])
            assert np.array_equal(predicted[accepted==5],expected[accepted==5,3])
        wrong=valid&(predicted!=truth)
        output.append(dict(group=group,distance=config(group)[1],patch=config(group)[0],rounds=config(group)[3],
            method=key,period=period,deadline=deadline,shots=count,first=begin,miss=(~valid).sum(),wrong=wrong.sum(),
            failed=(~valid|wrong).sum(),quick=base.sum(),dropped=(wait>=deadline).sum(),
            work_sec=np.sum(finish-wait)/1e6,overrun=(finish>deadline).sum(),
            p99_response=np.quantile(np.where(valid,release,deadline),.99),max_wait=wait.max(),
            members=attempt.sum()+base.sum(),complete=(accepted==mode).sum() if mode==5 else np.nan))
    save_npz(cached('service/'+stage+'/contest',group),dict(shot=shots,truth=truth,result=rows,settings=control,
             order=order,calibration=calibration,cal=cal,steps=steps,reference=reference,progress=progress))
    return output


def summarize(frame,stage):
    assert (frame.failed==frame.miss+frame.wrong).all()
    summaries=[]
    for scope,part in [('all',frame)]+[('distance_'+str(key),portion) for key,portion in frame.groupby('distance')]:
        groups=part.set_index(['method','group']).sort_index()
        selected=groups.loc['five']
        for key in ['fast','layer4','layer17','layer100']:
            base=groups.loc[key]
            assert np.array_equal(selected[['period','deadline','shots']],base[['period','deadline','shots']])
            gain=base.failed-selected.failed
            delta=np.column_stack([gain,base.miss-selected.miss,base.wrong-selected.wrong])
            assert np.array_equal(delta[:,0],delta[:,1]+delta[:,2])
            samples=resample(delta,selected.distance.to_numpy(),200 if stage=='smoke' else 10000)
            low,high,family_low,family_high=np.quantile(samples[:,0],[.025,.975,.025/4,1-.025/4])
            leave=gain.sum()-gain.groupby(selected.patch).sum()
            summaries.append(dict(scope=scope,reference=key,shots=selected.shots.sum(),failed=selected.failed.sum(),
                baseline=base.failed.sum(),net=gain.sum(),low=low,high=high,family_low=family_low,family_high=family_high,
                groups=len(gain),wins=(gain>0).sum(),min_leave=min(leave) if len(leave)>1 else np.nan,
                miss=selected.miss.sum(),ref_miss=base.miss.sum(),work_sec=selected.work_sec.sum(),ref_sec=base.work_sec.sum()))
    report=pd.DataFrame(summaries)
    home=RESULTS/'service'/stage
    frame.to_csv(home/'contest.csv',index=False)
    report.to_csv(home/'contest_stats.csv',index=False)
    print(report.round(1).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    stage=parser.parse_args().stage
    groups=sample_groups('smoke' if stage=='smoke' else 'all')
    np.random.default_rng(5366).shuffle(groups)
    rows=[]
    for index,group in enumerate(groups):
        rows.extend(run(group,stage))
        if (index+1)%10==0:
            print(index+1,group,flush=True)
    summarize(pd.DataFrame(rows),stage)
