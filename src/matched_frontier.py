from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import os

from experiment import np, RESULTS, cached, config, load, sample_groups, selection, split, save_npz
from ensemble_frontier import panel, options, pd
from layered_budget import allocate


ORDERS=('random','native_first','second_first')


def pools(raw):
    random=raw['oppose'].astype(bool)
    alternate=raw['other'].astype(bool)
    base=np.zeros(len(alternate),bool)
    score=raw['energy']
    yield random,score
    for first,second in ((base,alternate),(alternate,base)):
        votes=np.column_stack([first,second,random[:,:49]])
        start=np.column_stack([np.zeros(len(base),score.dtype),raw['gap']])
        yield votes,np.column_stack([start[:,::-1] if first is alternate else start,score[:,:49]])


def check(group,indices,raw):
    with np.load(cached('candidates','full-15/'+group)) as cache:
        votes=cache['predictions'][:,indices].T
    assert np.array_equal(votes[:,1],raw['base'])
    assert np.array_equal(votes[:,0]!=raw['base'],raw['other'])
    assert np.array_equal(votes[:,2:]!=raw['base'][:,None],raw['oppose'][:,:15])


def profile(job):
    group,small=job
    part=split(group)
    indices=slice(44000,44500) if small else selection(group,'test' if part=='familiar' else part)
    with np.load(cached('evidence',group)) as data:
        raw={key:data[key][indices] for key in ('base','wrong','other','energy','oppose','gap')}
    truth=load(group)['truth'][indices]
    assert np.array_equal(raw['base']!=truth,raw['wrong'])
    check(group,indices,raw)
    arrays=[]
    for votes,scores in pools(raw):
        assert votes.shape==scores.shape==(len(truth),51) and np.isfinite(scores).all()
        work,risk=panel(votes,scores,raw['wrong'],raw['other'],small)
        assert work.min()>=len(truth) and work.max()<=51*len(truth)
        arrays.append((work,risk))
    return np.array(arrays)


def efficient(work,risk):
    order=np.lexsort((risk,work))
    frontier=risk[order]
    return order[np.r_[True,frontier[1:]<np.minimum.accumulate(frontier)[:-1]]]


def solve(work,risk,shots,budget):
    indices=[efficient(cost,error) for cost,error in zip(work,risk)]
    length=max(map(len,indices))
    select=np.array([np.resize(items,length) for items in indices])
    upper=np.take_along_axis(work,select,axis=1)/shots
    error=np.take_along_axis(risk,select,axis=1)
    optimum,plan=allocate(upper,error,budget)
    price=optimum['price']
    dual=np.min(risk+price*work/shots,axis=1).sum()-price*budget
    assert np.isclose(dual,optimum['expected_errors'],rtol=1e-10,atol=1e-7)
    return optimum,plan,select


def run(stage,workers):
    small=stage=='smoke'
    groups=sample_groups('smoke' if small else 'all')
    path=RESULTS/'benchmark'/stage
    reference=pd.read_csv(RESULTS/'benchmark'/'held'/'groups.csv').set_index('group').loc[groups]
    if small:
        from wall_run import target
        reference['shots']=500
        for group in groups:
            indices=np.arange(44000,44500)
            predictions=target(group,indices)
            truth=load(group)['truth'][indices]
            reference.loc[group,'bounded5']=np.count_nonzero(predictions[:,3]!=truth)
            reference.loc[group,'bounded17']=np.count_nonzero(predictions[:,4]!=truth)
    count=min(workers,len(groups),max(1,(os.cpu_count() or 2)//4))
    with ProcessPoolExecutor(count) as pool:
        profiles=np.stack(list(pool.map(profile,[(group,small) for group in groups])))
    with np.load(path/'ensemble_options.npz') as original:
        assert np.array_equal(original['groups'],groups)
        assert np.array_equal(original['work'],profiles[:,0,0])
        assert np.array_equal(original['errors'],profiles[:,0,1])
    assert np.all(profiles[:,:,1,:2]==profiles[:,[0],1,:2])
    names=np.array([(order,*label) for order in ORDERS for label in options()])
    work,risk=[profiles[:,:,index].reshape(len(groups),-1) for index in (0,1)]
    assert work.shape==risk.shape==(len(groups),len(names))
    save_npz(path/'matched_options.npz',dict(groups=np.array(groups),work=work,errors=risk,options=names))
    summaries=[]
    choices=[]
    for scope,frame in [('all',reference)]+[('distance_'+str(key),part) for key,part in reference.groupby('distance')]:
        index=reference.index.get_indexer(frame.index)
        cost=work[index]
        error=risk[index]
        shots=frame.shots.sum()
        for candidates in (5,17):
            selected=frame['bounded'+str(candidates)].to_numpy()
            optimum,weights,mapping=solve(cost,error,shots,candidates)
            minimum=error.min(axis=1)
            gain=minimum-selected
            patch_gain=pd.Series(gain).groupby(frame.patch.to_numpy()).sum()
            summaries.append(dict(scope=scope,count=candidates,groups=len(frame),shots=shots,ours=selected.sum(),
                group_min=minimum.sum(),net=gain.sum(),wins=(gain>0).sum(),ties=(gain==0).sum(),
                leave_patch_min=gain.sum()-max(patch_gain) if len(patch_gain)>1 else np.nan,
                random_only=profiles[index,0,1].min(axis=1).sum(),global_min=error.sum(axis=0).min(),
                optimal_errors=optimum['expected_errors'],calls=optimum['used_sec']*shots,dual=optimum['dual_bound']))
            if scope!='all':
                continue
            for row,group in enumerate(frame.index):
                plans=[('free',error[row].argmin(),1.)]
                plans.extend(('budget',mapping[row,column],weights[row,column]) for column in np.flatnonzero(weights[row]>1e-9))
                for rule,action,share in plans:
                    order,mode,watch,total=names[action]
                    choices.append(dict(group=group,count=candidates,rule=rule,share=share,order=order,mode=mode,
                        watch=watch,total=total,shots=frame.shots.iloc[row],calls=cost[row,action],
                        errors=error[row,action],ours=selected[row],net=error[row,action]-selected[row]))
    result=pd.DataFrame(summaries)
    result.to_csv(path/'ensemble_matched.csv',index=False)
    pd.DataFrame(choices).to_csv(path/'ensemble_matched_plan.csv',index=False)
    print(result.round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    run(args.stage,args.workers)
