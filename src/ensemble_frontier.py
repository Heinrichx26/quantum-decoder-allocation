from experiment import np, RESULTS, config, cached, selection, split, sample_groups, load, save_npz
from layered_budget import allocate
from argparse import ArgumentParser
import pandas as pd


POOL=('vote','best','sum')


def options():
    return [('native',1,1),('second',1,1)]+[(pool,watch,total) for total in range(1,52)
                for watch in range(1,total+1) for pool in POOL]


def panel(votes,energy,truth,second,small):
    first=votes[:,0]
    first_error=(first!=truth).astype(np.int32)
    dissent=votes!=first[:,None]
    entry=np.where(dissent.any(axis=1),dissent.argmax(axis=1)+1,52)
    counts=np.bincount(entry,minlength=53).cumsum()
    nll=energy.astype(np.float64)
    weights=np.exp(nll.min(axis=1,keepdims=True)-nll)
    changes=np.cumsum(np.where(votes,weights,-weights),axis=1)
    votes_sum=votes.cumsum(axis=1)
    best=np.minimum.accumulate(nll,axis=1)
    best_index=np.maximum.accumulate(np.column_stack([np.zeros(len(votes),int),
                                 (nll[:,1:]<best[:,:-1])*np.arange(1,51)]),axis=1)
    best_vote=np.take_along_axis(votes,best_index,axis=1)
    work=[len(truth),len(truth)]
    failures=[truth.sum(),np.count_nonzero(second!=truth)]
    for total in range(1,52):
        lead=2*votes_sum[:,total-1].astype(int)-total
        margin=changes[:,total-1]
        predictions=[np.where(lead==0,first,lead>0),best_vote[:,total-1],np.where(margin==0,first,margin>0)]
        effects=np.column_stack([np.bincount(entry,weights=(pred!=truth)-first_error,minlength=53).cumsum()
                       for pred in predictions]).astype(np.int64)
        watchers=np.arange(1,total+1)
        calls=watchers*len(truth)+(total-watchers)*counts[watchers]
        risk=first_error.sum()+effects[watchers]
        if small:
            for watch in watchers:
                flag=dissent[:,:watch].any(axis=1)
                assert calls[watch-1]==np.where(flag,total,watch).sum()
                direct=[np.count_nonzero(np.where(flag,pred,first)!=truth) for pred in predictions]
                assert np.array_equal(risk[watch-1],direct)
        work.extend(np.repeat(calls,len(POOL)))
        failures.extend(risk.ravel())
    return np.asarray(work,dtype=np.int64),np.asarray(failures,dtype=np.int64)


def profile(group,small):
    part=split(group)
    held=selection(group,'test' if part=='familiar' else part)
    if small:
        held=slice(44000,44500)
    with np.load(cached('evidence',group)) as data:
        raw={key:data[key][held] for key in ('oppose','energy','base','wrong','other')}
    truth=load(group)['truth'][held]
    assert np.array_equal(raw['base']!=truth,raw['wrong'])
    return panel(raw['oppose'],raw['energy'],raw['wrong'],raw['other'],small)


def run(stage):
    small=stage=='smoke'
    groups=sample_groups('smoke' if small else 'all')
    names=options()
    path=RESULTS/'benchmark'/stage
    reference=pd.read_csv(RESULTS/'benchmark'/'held'/'groups.csv').set_index('group').loc[groups]
    work,errors=map(np.stack,zip(*(profile(group,small) for group in groups)))
    assert work.shape==errors.shape==(len(groups),len(names))
    if small:
        from wall_run import target
        reference['shots']=500
        for group in groups:
            shots=np.arange(44000,44500)
            expected=target(group,shots)
            truth=load(group)['truth'][shots]
            reference.loc[group,'bounded5']=np.count_nonzero(expected[:,3]!=truth)
            reference.loc[group,'bounded17']=np.count_nonzero(expected[:,4]!=truth)
    else:
        assert reference.shots.sum()==2380000
        assert np.array_equal(errors[:,0],reference.native)
        for method,pool in [('vote51','vote'),('sum51','sum')]:
            assert np.array_equal(errors[:,names.index((pool,51,51))],reference[method])
    save_npz(path/'ensemble_options.npz',dict(groups=np.array(groups),work=work,errors=errors,options=np.asarray(names)))
    rows=[]
    picks=[]
    aggregate=[('all',reference)]+[('distance_'+str(key),frame) for key,frame in reference.groupby('distance')]
    for scope,frame in aggregate:
        indices=reference.index.get_indexer(frame.index)
        cost=work[indices]
        risk=errors[indices]
        shots=frame.shots.sum()
        for count in [5,17]:
            used=count*shots
            chosen=frame['bounded'+str(count)]
            optimum,weight=allocate(cost/shots,risk,count)
            minimum=risk.min(axis=1)
            gain=minimum-chosen.to_numpy()
            patch_gain=pd.Series(gain).groupby(frame.patch.to_numpy()).sum()
            rows.append(dict(scope=scope,count=count,groups=len(frame),shots=shots,choices=len(names),budget=used,
                ours=chosen.sum(),group_min=minimum.sum(),global_min=risk.sum(axis=0).min(),wins=(gain>0).sum(),
                net=minimum.sum()-chosen.sum(),leave_patch_min=patch_gain.sum()-patch_gain.max() if len(patch_gain)>1 else np.nan,
                optimal_errors=optimum['expected_errors'],optimal_net=optimum['expected_errors']-chosen.sum(),
                calls=optimum['used_sec']*shots,dual=optimum['dual_bound'],marginal=optimum['price']/shots))
            for idx,choice in zip(*np.nonzero(weight>1e-7)):
                pool,watch,maximum=names[choice]
                picks.append(dict(scope=scope,count=count,group=frame.index[idx],share=weight[idx,choice],
                        pool=pool,watch=watch,maximum=maximum,calls=cost[idx,choice],errors=risk[idx,choice]))
    result=pd.DataFrame(rows)
    result.to_csv(path/'ensemble_frontier.csv',index=False)
    pd.DataFrame(picks).to_csv(path/'ensemble_plan.csv',index=False)
    print(result.round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
