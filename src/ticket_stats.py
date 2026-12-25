from argparse import ArgumentParser
from hashlib import sha256
from experiment import RESULTS, np, cached, config, split, load
from ticket_run import CORE, METHODS, LIMITS, samples, schedule, PERIOD
import pandas as pd
import json


FIELDS=['shots','failed','wrong','miss','busy_us','strict','deferred','skipped','certified','exact','capped','initial','updated','fix','harm']


def test_pair(pair,baseline,reps):
    assert np.array_equal(pair.shots,baseline.shots)
    difference=baseline[FIELDS]-pair[FIELDS]
    count=pair.shots.sum()
    delta=difference.failed.sum()
    half=difference.wrong+.5*difference.miss
    minimum=difference.failed.groupby(pair.patch).sum()
    flat=pair.groupby('patch').shots.sum()
    by_repeat=difference.failed.groupby(pair.repeat).sum()
    sample=pd.DataFrame(dict(net=difference.failed,half=half,busy=difference.busy_us,wrong=difference.wrong,
        miss=difference.miss,strict=difference.strict,ours=pair.failed,control=baseline.failed,shots=pair.shots))
    sample=sample.groupby(pair.group).sum()
    patch=sample.groupby([config(group)[0] for group in sample.index]).sum()
    row=dict(requests=count,unique=count//2,groups=len(sample),patches=len(patch),net=delta,
        gain_pp=100*delta/count,relative=delta/max(1,baseline.failed.sum()),net_half=half.sum(),
        net_work_us=difference.busy_us.sum(),net_wrong=difference.wrong.sum(),net_miss=difference.miss.sum(),
        equal_config_pp=100*(sample.net/sample.shots).mean(),patch_pp=100*(minimum/flat).mean(),
        joint_floor=min(half.sum(),delta),win=(sample.net>0).sum(),patch_wins=(patch.net>0).sum(),
        repeat0=by_repeat[0],repeat1=by_repeat[1],omit_net=delta-minimum.max() if len(patch)>1 else np.nan,
        omit_half=half.sum()-patch.half.max() if len(patch)>1 else np.nan)
    for label,matrix in [('config',sample),('patch',patch)]:
        if len(matrix)<2:
            continue
        weights=np.random.default_rng(105972).multinomial(len(matrix),np.full(len(matrix),1/len(matrix)),size=reps)
        values=weights@matrix[['net','half','busy','shots']].to_numpy()
        projected=count*values[:,:3]/values[:,3:]
        for index,name in enumerate(['net','half','work']):
            row[label+'_'+name+'_low'],row[label+'_'+name+'_high']=np.quantile(projected[:,index],[.025,.975])
        row[label+'_robust_low']=np.quantile(projected[:,:2].min(axis=1),.025/8)
    return row


def grouped(frame,small):
    contrasts=[]
    totals=[]
    reps=500 if small else 10000
    for (distance,workers,deadline),part in frame.groupby(['distance','workers','deadline']):
        counts=part.groupby(['group','method']).repeat.agg(['count','nunique'])
        assert counts.eq(2).all().all()
        assert (part.failed==part.wrong+part.miss).all() and (part.failed<=part.strict).all()
        assert (part.failed<=part.shots).all() and (part.deferred+part.skipped+part.certified+part.capped+part.exact<=part.shots).all()
        assert (part.strict==part.failed).all() if np.isinf(deadline) else True
        base=dict(distance=distance,workers=workers,deadline=deadline)
        for method,subset in part.groupby('method'):
            result=subset[FIELDS].sum().to_dict()
            totals.append(dict(**base,method=method,**result,unique=result['shots']/2,
                fail_rate=result['failed']/result['shots'],guess_rate=(result['wrong']+.5*result['miss'])/result['shots'],
                busy_per_shot=result['busy_us']/result['shots'],service_load=result['busy_us']/result['shots']/PERIOD/workers,
                final_only_cost=result['strict']-result['failed']))
        parts=part.set_index(['group','repeat','method'],drop=False).sort_index()
        ours=parts.xs('region',level='method')
        for method in sorted(set(part.method)-{'region'}):
            reference=parts.xs(method,level='method')
            assert ours.index.equals(reference.index)
            contrasts.append(dict(**base,reference=method,**test_pair(ours,reference,reps)))
    return pd.DataFrame(totals),pd.DataFrame(contrasts)


def records(stage,frame):
    home=RESULTS/'tickets'/stage
    protocol=json.loads((home/'protocol.json').read_text())
    assert list(METHODS)==protocol['method'] and list(LIMITS)==protocol['deadlines'] and protocol['period']==PERIOD
    for name,digest in protocol['hashes'].items():
        assert sha256((RESULTS.parent/name).read_bytes()).hexdigest()==digest, name
    details=[]
    for group,workers in protocol['ordered']:
        sub=frame[(frame.group==group)&(frame.workers==workers)&(frame.deadline==63)].sort_values('position')
        path=cached('tickets/'+stage+'/workers'+str(workers),group)
        with np.load(path) as saved:
            order=saved['order']
            truth=saved['truth']
            shots=saved['shots']
            assert np.array_equal(order,schedule(group,stage,workers))
            assert np.array_equal(shots,samples(group,stage)) and np.array_equal(truth,load(group)['truth'][shots])
            assert np.array_equal(np.asarray(METHODS)[order],sub.method)
            trace=saved['trace']
        assert np.array_equal(trace[:, :, 4].shape,(len(sub),len(shots)))
        labels=trace[:,:,12:15].astype(int)
        delivered=trace[:,:,9:12]
        available=(delivered<=63)&(delivered>=0)
        decisions=np.full(available.shape[:2],-1)
        for depth in range(3):
            valid=available[:,:,depth]
            decisions[valid]=labels[:,:,depth][valid]
        fail=(decisions!=truth).astype(int)
        miss=(decisions<0).astype(int)
        assert np.array_equal(fail.sum(axis=1),sub.failed) and np.array_equal(miss.sum(axis=1),sub.miss)
        where=order==2
        proposed=trace[where]
        pre=labels[where,:,1]
        pre=np.where(pre>=0,pre,labels[where,:,0])
        assert np.all((pre==labels[where,:,2])|(proposed[:,:,4]!=2))
        if 8 in order:
            unfiltered=trace[order==8]
            check=(proposed[:,:,4]==2)&(unfiltered[:,:,4]>=2)&(unfiltered[:,:,4]<=4)
            assert np.all((unfiltered[:,:,14]==pre)|~check)
        if stage=='held':
            assert workers==CORE[config(group)[1]] and (shots[0]>=40000 or split(group)!='familiar')
        rawstatus=proposed[:,:,4]
        completed=rawstatus>=2
        completed&=rawstatus!=5
        received=proposed[:,:,11]
        ontime=(received<=63)&completed
        net=(pre!=truth).astype(int)-(proposed[:,:,14]!=truth).astype(int)
        impact=proposed[:,:,14]!=pre
        window=proposed[:,:,9:12].max(axis=2)
        first=np.where(proposed[:,:,9]>=0,proposed[:,:,9],proposed[:,:,10])
        for run in range(2):
            details.append(dict(group=group,workers=workers,repeat=run,distance=config(group)[1],
                shots=len(shots),unique_start=shots[0],unique_end=shots[-1],checked=check[run].sum() if 8 in order else np.nan,
                completed=completed[run].sum(),useful=(impact[run]&completed[run]).sum(),
                saved=net[run][ontime[run]].sum(),potential=net[run][completed[run]].sum(),
                missed_gain=net[run][completed[run]&~ontime[run]].sum(),mean_first=first[run].mean(),
                mean_last=window[run].mean(),p99_first=np.quantile(first[run],.99),p99_last=np.quantile(window[run],.99),
                digest=sha256(path.read_bytes()).hexdigest() if run==0 else ''))
    return pd.DataFrame(details)


def main(stage):
    home=RESULTS/'tickets'/stage
    frame=pd.read_csv(home/'outcomes.csv')
    details=records(stage,frame)
    totals,pairs=grouped(frame,stage=='smoke')
    merged=totals.query('method=="region" and deadline==63').merge(details.groupby(['distance','workers']).saved.sum().reset_index())
    assert np.array_equal(merged.saved,merged.fix-merged.harm)
    for name,data in [('totals',totals),('paired',pairs),('reconciliation',details)]:
        data.to_csv(home/(name+'.csv'),index=False)
    print(pairs.query('deadline==63 and distance==5')[['workers','reference','requests','net','net_half','net_wrong','net_miss',
          'config_net_low','config_net_high','patch_wins','repeat0','repeat1','omit_net']].round(2).to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','held','load'])
    main(parser.parse_args().stage)
