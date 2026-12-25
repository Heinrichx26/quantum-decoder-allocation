from experiment import np, RESULTS, config, read_cache, sample_groups, split, cached
from transfer import groups, describe, PUBLIC
import pandas as pd
from argparse import ArgumentParser


def blocks(chip,stage):
    small=stage=='smoke'
    willow=chip=='willow'
    folder='prior_check/'+stage if willow else 'transfer/'+stage+'/pij'
    work=sample_groups('smoke' if small else 'all') if willow else groups()
    entries=[]
    width=(25 if willow else 50) if small else 250
    for group in work:
        if small and not cached(folder,group).exists():
            continue
        data=read_cache(folder,group)
        if willow:
            patch,distance,basis,rounds=config(group)
            meta=dict(group=group,patch=patch,distance=distance,basis='XZ'[basis],rounds=rounds,part=split(group))
            names=['base','libra','harmony','union5','single5','dual5','union17','single17','dual17']
            pairs=[('single17',key) for key in ['union17','libra','harmony','base','single5']]+[('dual17','single17'),('dual17','libra'),('single5','union17')]
            fields=['single17_limited','union17_limited','single5_limited']
        else:
            meta=describe(group)
            names=['base','single','five','union','minimum','joint',*PUBLIC]
            pairs=[('joint',key) for key in names if key!='joint']+[('five','union')]
            fields=['joint_fallback','joint_shortened','joint_base_only','union_fallback','five_fallback']
            meta.update(floor_even=int(data['floor_0']),floor_odd=int(data['floor_1']))
        wrong={key:data[key]!=data['truth'] for key in names}
        flags={key:data[key] for key in fields}
        assert (np.diff(data['shot'])==1).all()
        for first,other in pairs:
            flags[first+'_fix_'+other]=wrong[other]&~wrong[first]
            flags[first+'_loss_'+other]=~wrong[other]&wrong[first]
        frame=pd.DataFrame({name:vec.reshape(-1,width).sum(axis=1) for name,vec in {**wrong,**flags}.items()})
        entries.append(frame.assign(**meta,start=data['shot'][::width],shots=width))
    return pd.concat(entries,ignore_index=True),pairs


def summarize(frame,pairs,chunk,reps):
    rng=np.random.default_rng(2967+chunk)
    part=frame.groupby('group',sort=True)
    size=int(frame.shots.iloc[0])
    assert frame.shots.nunique()==1 and part.size().nunique()==1
    columns=part.size().iloc[0]//chunk
    first=part.first()
    gains=np.array([(frame[other]-frame[name]).to_numpy() for name,other in pairs]).T
    assert all((frame[other]-frame[name]==frame[name+'_fix_'+other]-frame[name+'_loss_'+other]).all() for name,other in pairs)
    gains=gains[np.concatenate([indices for indices in part.indices.values()])].reshape(len(first),columns,chunk,len(pairs)).sum(axis=2)
    assert np.all(gains.sum(axis=(0,1))==np.array([frame[other].sum()-frame[name].sum() for name,other in pairs]))
    weights=rng.multinomial(columns,np.full(columns,1/columns),size=(len(first),reps))
    draws=weights.astype(float)@gains
    scopes={'all':np.arange(len(first))}
    for key in ('distance','basis','rounds','patch','part'):
        if key in first:
            for value,indices in first.groupby(key).indices.items():
                scopes[key+'_'+str(value)]=indices
    summary=[]
    totals=part.sum(numeric_only=True)
    for label,indices in scopes.items():
        rows=totals.iloc[indices].sum()
        sample=draws[indices].sum(axis=0)
        lower,upper=np.quantile(sample,[.025,.975],axis=0)
        adj_low,adj_high=np.quantile(sample,[.025/len(pairs),1-.025/len(pairs)],axis=0)
        for index,(name,other) in enumerate(pairs):
            summary.append(dict(scope=label,block=chunk*size,method=name,reference=other,shots=rows.shots,
                errors=rows[name],baseline=rows[other],net=rows[other]-rows[name],low=lower[index],high=upper[index],
                family_low=adj_low[index],family_high=adj_high[index],rescues=rows[name+'_fix_'+other],harms=rows[name+'_loss_'+other],
                wins=(gains[indices,:,index].sum(axis=1)>0).sum(),groups=len(indices)))
    return pd.DataFrame(summary)


def run(stage):
    for chip in ('willow','sycamore'):
        frame,pairs=blocks(chip,stage)
        if stage=='held':
            assert frame.shots.sum()==(280000 if chip=='willow' else 520000)
        path=RESULTS/'transfer'/stage
        frame.to_csv(path/(chip+'_blocks.csv'),index=False)
        iterations=200 if stage=='smoke' else 8000
        analysis=pd.concat([summarize(frame,pairs,chunk,iterations) for chunk in [1,4]])
        analysis.to_csv(path/(chip+'_stats.csv'),index=False)
        print(analysis.query('scope=="all" and block==block.max()')[['method','reference','net','low','high','family_low','family_high','wins']].round().to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
