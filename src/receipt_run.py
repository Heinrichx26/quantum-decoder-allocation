from argparse import ArgumentParser
from experiment import np, RESULTS, cached, sample_groups, config, read_cache, load, save_npz
from stream_trace import prepare, LIB, ctypes, zlib
from contest_run import MODES, settings
from layered_budget import stages
from service_stats import resample
import pandas as pd


RECEIPT=LIB.receipt
RECEIPT.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*13


def validate(mode,labels,accepted,options):
    valid=labels>=0
    fallback=valid&(accepted==0)
    assert np.array_equal(labels[fallback],options['fast'][1][fallback,0])
    if mode.startswith('layer'):
        other=valid&~fallback
        depth=accepted[other].astype(int)-1
        assert np.all((0<=depth)&(depth<options[mode][1].shape[1]))
        assert np.array_equal(labels[other],options[mode][1][np.flatnonzero(other),depth])
    elif mode=='five':
        assert np.isin(accepted[valid],[0,1,5]).all()
        for count,column in [(1,0),(5,1)]:
            active=valid&(accepted==count)
            assert np.array_equal(labels[active],options['five'][1][active,column])
    else:
        assert np.all(accepted[valid]==0)


def run(group,stage):
    small=stage=='smoke'
    saved=read_cache('service/'+stage+'/layered',group)
    start=int(saved['calibration'])
    shots=saved['shot'][start:]
    assert len(shots)==(100 if small else 1000) and (np.diff(shots)==1).all()
    assert saved['shot'][start-1]<shots[0]-24
    times=stages(saved)
    background=times['layer17'][0][:start,-1]
    profile=saved['output'][:start]
    steps=saved['elapsed'][:start,:,None]
    rng=np.random.default_rng(38911+zlib.crc32(group.encode()))
    sequence=rng.permutation(list(MODES))
    order=np.concatenate([sequence,sequence[::-1]])
    plans=settings(profile,steps,order)
    plans[:,1]=background.mean()
    plans[:,2]=np.quantile(background,.99)
    from reserve import envelope
    plans[:,5]=envelope(profile[:,7],plans[0,1],1)[0]
    packed,size,arrays,owners=prepare(group,100)
    raw=np.ascontiguousarray(packed[shots[0]-24:shots[-1]+1])
    outgoing=np.full((len(order),len(shots),6),np.nan)
    incoming=np.full((len(order),len(shots),4),np.nan)
    status=RECEIPT(*size,len(shots),raw.shape[1],len(order),*[item.ctypes.data for item in [*arrays,raw,plans,outgoing,incoming]])
    if status:
        raise RuntimeError(group)
    assert np.all(np.isfinite(outgoing)) and np.all(np.isfinite(incoming))
    truth=load(group)['truth'][shots]
    assert np.array_equal(truth,saved['truth'][start:])
    options={key:(elapsed[start:],answers[start:]) for key,(elapsed,answers) in times.items()}
    rows=[]
    for trial,(mode,control,sent,received) in enumerate(zip(order,plans,outgoing,incoming)):
        _,period,deadline,*rest=control
        wait,issued,attempt,accepted,committed,finish=sent.T
        labels,depth,delivered,closed=received.T
        valid=labels>=0
        assert (finish>=committed).all() and (finish>=wait).all()
        assert (wait[1:]+1e-5>=finish[:-1]-period).all()
        assert np.all(valid<=(issued>=0)) and np.all(depth[valid]<=accepted[valid])
        assert np.all(delivered<=deadline) and np.all(delivered[valid]>=wait[valid])
        assert np.all((closed>=delivered)&(closed>=0)) and (committed<=deadline).all()
        validate(mode,issued,accepted,options)
        validate(mode,labels,depth,options)
        last=valid&(depth==accepted)
        assert np.array_equal(labels[last],issued[last]) and np.all(delivered[last]>=committed[last])
        failed=(~valid)|(labels!=truth)
        strict=(finish>deadline)|(issued!=truth)
        rows.append(dict(group=group,distance=config(group)[1],patch=config(group)[0],rounds=config(group)[3],
            method=mode,repeat=trial//len(MODES),position=trial%len(MODES),period=period,deadline=deadline,
            shots=len(shots),wrong=(valid&(labels!=truth)).sum(),miss=(~valid).sum(),failed=failed.sum(),
            producer_miss=(issued<0).sum(),receiver_miss=((issued>=0)&~valid).sum(),older=(valid&~last).sum(),
            strict_miss=(finish>deadline).sum(),strict_fail=strict.sum(),work_sec=(finish-wait).sum()*1e-6,
            makespan_sec=((len(shots)-1)*period+max(finish[-1],closed[-1]))*1e-6,
            response_p99=np.quantile(np.where(valid,delivered,deadline),.99)))
    save_npz(cached('service/'+stage+'/receipt',group),dict(shot=shots,truth=truth,order=order,
        settings=plans,outgoing=outgoing,incoming=incoming,calibration=saved['shot'][:start]))
    return rows


def summarize(frame,stage):
    assert (frame.failed==frame.miss+frame.wrong).all()
    assert (frame.miss==frame.producer_miss+frame.receiver_miss).all()
    assert frame.groupby(['group','method']).position.sum().eq(len(MODES)-1).all()
    assert frame.groupby('group')[['period','deadline','shots']].nunique().max().max()==1
    scopes=[('all',frame)]+[('repeat_'+str(key),part) for key,part in frame.groupby('repeat')]
    scopes.extend(('distance_'+str(key),part) for key,part in frame.groupby('distance'))
    columns=['shots','wrong','miss','failed','receiver_miss','older','strict_miss','strict_fail','work_sec','makespan_sec']
    output=[]
    reps=200 if stage=='smoke' else 20000
    for label,part in scopes:
        totals=part.groupby(['method','group'])[columns].sum()
        ours=totals.loc['five']
        sites=[config(name)[0] for name in ours.index]
        distances=np.array([config(name)[1] for name in ours.index])
        for method in ('fast','layer4','layer17','layer100'):
            reference=totals.loc[method]
            assert ours.index.equals(reference.index) and np.array_equal(ours.shots,reference.shots)
            delta=reference[['wrong','failed']]-ours[['wrong','failed']]
            by_site=delta.groupby(sites).sum()
            group_draws=resample(delta.to_numpy(),distances,reps)
            patch_draws=resample(by_site.to_numpy(),np.ones(len(by_site)),reps)
            low,high=np.quantile(group_draws[:,1],[.025,.975])
            tail=.025/8
            summary=dict(scope=label,reference=method,groups=len(ours),patches=len(by_site),
                unique=part.groupby('group').shots.first().sum(),requests=ours.shots.sum(),
                net=delta.failed.sum(),low=low,high=high,family_low=np.quantile(group_draws[:,1],tail),
                patch_low=np.quantile(patch_draws[:,1],tail) if len(by_site)>1 else np.nan,
                endpoint_lower=np.quantile(group_draws,tail,axis=0).min(),wins=(delta.failed>0).sum(),
                leave_min=delta.failed.sum()-by_site.failed.max() if len(by_site)>1 else np.nan)
            for key in columns[1:]:
                summary[key]=ours[key].sum()
                summary['ref_'+key]=reference[key].sum()
            output.append(summary)
    report=pd.DataFrame(output)
    folder=RESULTS/'service'/stage
    frame.to_csv(folder/'receipt.csv',index=False)
    report.to_csv(folder/'receipt_stats.csv',index=False)
    print(report.query('scope=="all"').round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    args=parser.parse_args()
    groups=sample_groups('smoke' if args.stage=='smoke' else 'all')
    np.random.default_rng(27151).shuffle(groups)
    rows=[]
    for index,group in enumerate(groups):
        rows.extend(run(group,args.stage))
        if (index+1)%10==0:
            print(index+1,group,flush=True)
    summarize(pd.DataFrame(rows),args.stage)
