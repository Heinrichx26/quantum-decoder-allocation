from experiment import config, selection, sample_groups, read_cache, load, RESULTS, np, save_npz, cached
from marginal_control import resolve, service, dispatch, train, priorities, STEPS
from pathlib import Path
import zlib
import argparse
import pandas as pd


SPLITS=('test','unseen','duration')
VARIANTS=('index','myopic','uncertainty','random','conflict')
BLOCK=250
BUDGETS=(3,6,12)


def groups(stage):
    if stage=='smoke':
        return [(group,'smoke',slice(30000,31000)) for group in sample_groups('smoke')]
    parts=SPLITS if stage=='held' else ('validation',)
    return [(group,part,selection(group,part)) for part in parts for group in sample_groups('all') if selection(group,part).stop!=0]


def read(group,entry):
    mass=read_cache('refine',group)
    mass={key:(array[:,entry] if key=='us' else array[entry]) for key,array in mass.items()}
    evidence={key:array[entry] for key,array in read_cache('evidence',group).items()}
    return mass,evidence


def fit(small):
    reference={}
    def examples():
        for group in sample_groups('smoke' if small else 'familiar'):
            entry=slice(0,1200) if small else selection(group,'train')
            mass,evidence=read(group,entry)
            bucket=config(group)[1::2]
            reference.setdefault(bucket,[]).append(service(mass)[:,1:].mean(axis=0))
            yield group,resolve(mass),evidence['other'],evidence['wrong']
    model=train(examples())
    mean={key:np.mean(items,axis=0) for key,items in reference.items()}
    assert np.all(model['count'].sum(axis=1)==(3600 if small else 840000))
    return model,mean


def aggregations(oppose,energy):
    costs=energy.astype(np.float64)
    minimum=costs.min(axis=1,keepdims=True)
    weights=np.exp(minimum-costs)
    return {'vote':oppose.sum(axis=1)>oppose.shape[1]/2,
            'best':np.min(np.where(oppose,costs,np.inf),axis=1)<np.min(np.where(oppose,np.inf,costs),axis=1),
            'sum':np.sum(np.where(oppose,weights,-weights),axis=1)>0.}


def compare_methods(group,entry,mass,evidence):
    record=load(group)
    truth=record['truth'][entry]
    wrong=evidence['wrong']
    assert np.array_equal(evidence['base']!=truth,wrong)
    errors={key:record[key][entry]!=truth for key in ['base','second','libra','harmony','si_harmony']}
    matching=read_cache('matching',group)
    for key in ['mwpm','corr']:
        errors[key]=matching[key][entry]!=truth
    errors['native']=wrong
    odds=resolve(mass)
    for key in ['seed','alt_only','joint','narrow','closed','no_alt','wide','deep']:
        errors[key]=wrong^(mass[key]<0)
    agree={}
    for count,level in [(5,1),(17,2),(51,None)]:
        if level is None:
            votes=evidence['oppose'].astype(bool)
            scores=evidence['energy']
        else:
            votes=np.column_stack([np.zeros_like(wrong),evidence['other'],evidence['oppose'][:,:count-2]]).astype(bool)
            scores=np.column_stack([np.zeros(len(wrong)),evidence['gap'],evidence['energy'][:,:count-2]])
            errors['mass'+str(count)]=wrong^(odds[:,level]<0)
            agree[count]=~votes.any(axis=1)
            assert not np.any(np.isposinf(odds[:,level])&~agree[count])
        for name,flip in aggregations(votes,scores).items():
            errors[name+str(count)]=wrong^flip
    first=evidence['oppose'][:,:4].sum(axis=1)
    errors['layer4_51']=np.where((first==4)|(first==0),wrong^(first==4),errors['best51'])
    return errors,agree,matching


def add_schedule(group,model,reference,mass,evidence,errors):
    times=service(mass)
    odds=resolve(mass)
    size=len(odds)
    rng=np.random.default_rng(zlib.crc32(group.encode()))
    order=rng.permutation(size)
    distance,rounds=config(group)[1::2]
    reference_cost=reference[distance,min(rounds,30)].sum()/STEPS.sum()
    elapsed=times[:,1:]
    rows=[]
    for variant in VARIANTS:
        first,second=priorities(group,model,odds,evidence['other'],variant,rng)
        for deadline in (False,True):
            unit='time' if deadline else 'calls'
            for budget in BUDGETS:
                label=unit+'_'+variant+str(budget)
                capacity=budget*(reference_cost if deadline else 1.)
                depth,waste=dispatch(first,second,elapsed,order,BLOCK,capacity,deadline)
                selected=depth[:,None]>np.arange(2)
                consumed=(elapsed*selected).sum(axis=1)
                calls=selected@STEPS
                spent=consumed if deadline else calls
                assert np.all(spent.reshape(-1,BLOCK).sum(axis=1)<=capacity*BLOCK+1e-5)
                assert np.all((depth>=0)&(depth<=2))
                errors[label]=evidence['wrong']^(odds[np.arange(size),depth]<0)
                rows.append(dict(policy=label,unit=unit,budget=budget,capacity=capacity,base_us=times[:,0].mean(),
                    added_us=consumed.mean(),added_calls=calls.mean(),started_overrun_us=waste.mean(),
                    overruns=np.count_nonzero(waste),mid=selected[:,0].sum(),last=selected[:,1].sum(),errors=errors[label].sum()))
    return rows


def compare_subset(group,entry,errors,matching):
    paired=read_cache('paired',group)
    extra=read_cache('hamld/sample',group)
    actual=load(group)['truth']
    rows=[]
    for method in ('gari','lsd','forest','relay','hamld'):
        if method!='hamld' and method not in paired:
            continue
        if method=='hamld':
            shots=extra['indices']
            valid=extra['valid']
            answers=extra['answers']
            duration=extra['us']
        else:
            shots=paired['indices']
            valid=paired[method+'_ok']
            answers=paired[method]
            duration=paired[method+'_us']
        indices=shots-(entry.start or 0)
        assert indices.min()>=0 and indices.max()<len(errors['native'])
        incorrect=answers!=actual[shots]
        fallback=matching['corr'][shots]!=actual[shots]
        final=np.where(valid,incorrect,fallback)
        for other in ['mass5','mass17','bounded5','bounded17','libra','harmony','corr','native','calls_index3']:
            reference=errors[other][indices]
            rows.append(dict(method=method,comparison=other,shots=len(shots),unresolved=(~valid).sum(),
                valid_errors=(valid&incorrect).sum(),valid_comparison=(valid&reference).sum(),
                including_fallback=final.sum(),comparison_errors=reference.sum(),
                rescues=(final&~reference).sum(),harms=(~final&reference).sum(),
                native_all_errors=incorrect.sum(),mean_us=duration.mean()))
    return rows


def diagnostics(mass,evidence,errors,agree,prefix='mass'):
    for count,level,key,fallback in [(5,1,'joint','narrow'),(17,2,'deep','wide')]:
        miss=np.isnan(mass[key]);both=miss&np.isnan(mass[fallback]);selected=errors[prefix+str(count)]
        times=mass['us'][:count].sum(axis=0)+mass[key+'_us']+miss*mass[fallback+'_us']
        for status,mask in [('all',np.ones(len(miss),bool)),('agree',agree[count]),('conflict',~agree[count]),('fallback',miss)]:
            references=['native','best'+str(count),'sum'+str(count),'harmony','libra']
            if prefix=='bounded':
                references.append('mass'+str(count))
                if count==5:
                    references.append('best_region')
            for reference in references:
                baseline=errors[reference]
                yield dict(kind=prefix,count=count,subset=status,reference=reference,shots=mask.sum(),
                    rescue=(mask&baseline&~selected).sum(),harm=(mask&~baseline&selected).sum(),
                    baseline=(mask&baseline).sum(),errors=(mask&selected).sum(),
                    two_classes=(mask&np.isfinite(resolve(mass)[:,level])).sum(),
                    fallback=(mask&miss).sum(),exhausted=(mask&both).sum(),
                    total_us=times[mask].sum(dtype=float),trellis_us=mass[key+'_us'][mask].sum(dtype=float))


def evaluate(stage):
    destination=RESULTS/'benchmark'/stage
    destination.mkdir(exist_ok=True,parents=True)
    model,reference=fit(stage=='smoke')
    save_npz(destination/'model.npz',model)
    output={name:[] for name in ('groups','blocks','subsets','schedule','paired')}
    for group,part,entry in groups(stage):
        mass,evidence=read(group,entry)
        errors,agree,matching=compare_methods(group,entry,mass,evidence)
        patch,distance,basis,rounds=config(group)
        identity=dict(part=part,group=group,patch=patch,distance=distance,basis=basis,rounds=rounds)
        def append(name,rows):
            output[name].extend({**identity,**row} for row in rows)
        append('schedule',add_schedule(group,model,reference,mass,evidence,errors))
        append('subsets',diagnostics(mass,evidence,errors,agree))
        bundle=read_cache('contraction/'+stage,group)
        assert np.array_equal(bundle['indices'],np.arange(50000)[entry])
        bounded=dict(mass,**bundle)
        odds=resolve(bounded)
        errors['best_region']=evidence['wrong']^(bundle['best_region']<0)
        for count,level in [(5,1),(17,2)]:
            errors['bounded'+str(count)]=evidence['wrong']^(odds[:,level]<0)
            assert not np.any(agree[count]&(errors['best'+str(count)]^errors['native']))
        append('subsets',diagnostics(bounded,evidence,errors,agree,'bounded'))
        if part in ('test','unseen'):
            append('paired',compare_subset(group,entry,errors,matching))
        size=len(evidence['base'])
        append('groups',[dict(shots=size,**{key:mask.sum() for key,mask in errors.items()})])
        blocks={key:mask.reshape(-1,BLOCK).sum(axis=1) for key,mask in errors.items()}
        for count in agree:
            for name in ['mass','bounded']:
                delta=errors['native'].astype(int)-errors[name+str(count)]
                blocks['agree_'+name+str(count)]=(delta*agree[count]).reshape(-1,BLOCK).sum(axis=1)
        append('blocks',pd.DataFrame(blocks).assign(start=np.arange(0,size,BLOCK)+(entry.start or 0)).to_dict('records'))
    for name,rows in output.items():
        if rows:
            pd.DataFrame(rows).to_csv(destination/(name+'.csv'),index=False)
    frame=pd.DataFrame(output['groups'])
    assert frame.shots.sum()=={'smoke':3000,'validation':280000,'held':2380000}[stage]
    print(frame.groupby('part')[['shots','native','best5','best_region','mass5','bounded5','bounded17','harmony','libra','calls_index3','calls_uncertainty3']].sum().T)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','validation','held'])
    evaluate(parser.parse_args().stage)
