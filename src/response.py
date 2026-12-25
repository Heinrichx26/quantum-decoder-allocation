from argparse import ArgumentParser
from hashlib import sha256
from experiment import np, RESULTS, cached, save_npz
from series_run import NAMES, LIMITS, PERIOD, order_for, location, cases
import pandas as pd
import json


BAND=(46.,80.)
POINTS=(*LIMITS,np.inf)
PRIMARY=('prefix','last','disagreement','always','two_priors','native')


def increments(part,truth):
    times=part[:,5:8]
    labels=part[:,8:11]
    assert np.all((times>=0)==(labels>=0))
    prior=np.full(len(truth),-1,np.int8)
    changes=[]
    for level in range(3):
        seen=times[:,level]>=0
        previous=prior[seen]
        current=labels[seen,level]
        delta_miss=-(previous==-1).astype(int)
        delta_wrong=(current!=truth[seen]).astype(int)-((previous>=0)&(previous!=truth[seen])).astype(int)
        effect=(delta_miss!=0)|(delta_wrong!=0)
        changes.append(np.column_stack([times[seen,level][effect],delta_miss[effect],delta_wrong[effect]]))
        prior[seen]=current
    assert (prior>=0).all()
    return np.vstack(changes),prior


def curve(part,truth):
    events,final=increments(part,truth)
    when,miss,wrong=events.T
    order=when.argsort()
    keys=when[order]
    missing=len(truth)+np.r_[0,np.cumsum(miss[order],dtype=int)]
    errors=np.r_[0,np.cumsum(wrong[order],dtype=int)]
    indices=keys.searchsorted(POINTS,side='right')
    assert missing[-1]==0 and errors[-1]==(final!=truth).sum()
    last=part[:,5:8].max(axis=1)
    observed=(part[:,5:8]>=0)&(part[:,5:8]<=63)
    current=np.where(observed[:,2],part[:,10],np.where(observed[:,1],part[:,9],np.where(observed[:,0],part[:,8],-1)))
    offset=POINTS.index(63)
    assert (current<0).sum()==missing[indices[offset]] and (current!=truth).sum()==errors[indices[offset]]+missing[indices[offset]]
    missing_truth=truth[current<0]
    lower,upper=BAND
    share=np.clip((upper-when)/(upper-lower),0,1)
    averages=dict(mean_miss=len(truth)+miss@share,mean_wrong=wrong@share,
        miss_ones63=missing_truth.sum(),miss_zeros63=len(missing_truth)-missing_truth.sum())
    cut=keys.searchsorted(lower,side='right')
    within=(when>lower)&(when<=upper)
    shifts=np.vstack([[lower,missing[cut],errors[cut]],events[within]])
    assert np.allclose([averages['mean_miss'],averages['mean_wrong']],np.clip((upper-shifts[:,0])/(upper-lower),0,1)@shifts[:,1:])
    strict=[int(np.sum((last>point)|(final!=truth))) for point in POINTS]
    result=pd.DataFrame(dict(deadline=POINTS,miss=missing[indices],wrong=errors[indices],strict=strict))
    result['failed']=result.miss+result.wrong
    assert (result.failed<=result.strict).all()
    return result,averages,shifts


def report(traces,order,truth,group,workers):
    outcomes=[]
    jumps={}
    experiment=int(group.split('/')[0].split('_')[-1])
    for position,(mode,part) in enumerate(zip(order,traces)):
        frame,average,events=curve(part,truth)
        name=NAMES[mode]
        jumps.setdefault(name,[]).append(events)
        first=np.where(part[:,5:8]>=0,part[:,5:8],np.inf).min(axis=1)
        eligible=part[:,7]>=0
        reached=eligible&(part[:,9]>=0)
        fixed=(part[:,9]!=truth)&(part[:,10]==truth)&reached
        spoiled=(part[:,9]==truth)&(part[:,10]!=truth)&reached
        agreed=part[:,8]==part[:,9]
        stats=dict(**average,workers=workers,method=name,group=group,experiment=experiment,basis=group.split('/')[2],
            repeat=position//(len(order)//2),position=position,shots=len(truth),busy_us=np.sum(part[:,1]-part[:,0]),
            late_start=(part[:,0]>63).sum(),deferred=(part[:,4]==5).sum(),skipped=(part[:,4]==1).sum(),
            certified=(part[:,4]==2).sum(),capped=(part[:,4]==3).sum(),resolved=(part[:,4]==4).sum(),
            early_us=first.sum(),early_p99=np.quantile(first,.99),last_us=part[:,5:8].max(axis=1).sum())
        def ontime(mask):
            return np.sort(part[mask,7]).searchsorted(POINTS,side='right')
        frame['rescued']=ontime(fixed)
        frame['spoiled']=ontime(spoiled)
        frame['agreed_net']=ontime(agreed&fixed)-ontime(agreed&spoiled)
        outcomes.append(frame.assign(**stats))
    combined={}
    for name,arrays in jumps.items():
        assert len(arrays)==2
        points=np.vstack(arrays)
        combined[name]=pd.DataFrame(points,columns=['when','miss','wrong']).groupby('when').sum()
    return pd.concat(outcomes,ignore_index=True),combined


def read(stage):
    root=RESULTS/'capacity'/stage
    document=json.loads((root/'protocol.json').read_text())
    assert tuple(document['names'])==NAMES and document['period']==PERIOD
    if stage=='series':
        assert tuple(document['primary_contrasts'])==PRIMARY and tuple(document['band_us'])==BAND
        assert document['policy']=={'1':'prefix','2':'region'}
    for name,digest in document['hashes'].items():
        if name.endswith('series_run.py') and stage!='series':
            continue
        assert sha256((RESULTS.parent/name).read_bytes()).hexdigest()==digest,name
    events={}
    frames=[]
    datasets=[]
    for group,workers in document['jobs']:
        path=cached('capacity/'+stage+'/workers'+str(workers),group)
        with np.load(path) as raw,np.load(location(group)) as source:
            order=raw['order']
            shots=raw['shots']
            truth=raw['truth']
            assert np.array_equal(shots,np.arange(50000-len(shots),50000))
            assert np.array_equal(order,order_for(group,workers,stage))
            assert np.array_equal(truth,source['truth'][shots])
            reference={name:(raw[name]!=truth).sum() for name in ('base','harmony','si_harmony','second')}
            assert all(np.array_equal(raw[name],source[name][shots]) for name in reference)
            data=raw['trace']
        assert data.shape==(len(order),len(shots),11)
        datasets.append(dict(group=group,workers=workers,shots=len(shots),first=shots[0],last=shots[-1],
            trace_hash=sha256(path.read_bytes()).hexdigest(),**reference))
        frame,shifts=report(data,order,truth,group,workers)
        frames.append(frame)
        for name,amount in shifts.items():
            events.setdefault((workers,name,int(frame.experiment.iloc[0])),[]).append(amount)
    frame=pd.concat(frames,ignore_index=True)
    assert set(frame.group)==set(cases(stage))
    frame['half']=frame.wrong+.5*frame.miss
    frame['average']=frame.mean_miss+frame.mean_wrong
    frame.to_csv(root/'outcomes.csv',index=False)
    pd.DataFrame(datasets).to_csv(root/'records.csv',index=False)
    summed=frame.groupby(['workers','deadline','method'])[['shots','failed','miss','wrong','half','average','strict','busy_us','rescued','spoiled','agreed_net','certified','capped','resolved','deferred','skipped']].sum()
    summed.to_csv(root/'totals.csv')
    compressed={}
    for (workers,name,sample),items in events.items():
        assert len(items)==2
        combined=pd.concat(items).groupby(level=0).sum().sort_index()
        compressed[f'{workers}_{name}_{sample}']=combined.reset_index().values
    save_npz(root/'steps.npz',compressed)
    print(summed.reset_index().query('deadline==63')[['workers','method','shots','failed','wrong','miss','average','rescued','spoiled','agreed_net','busy_us']].round().to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    read(parser.parse_args().stage)
