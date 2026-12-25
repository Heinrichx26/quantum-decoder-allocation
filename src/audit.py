from experiment import RESULTS, np, load, catalog, sample_groups, config, read_cache, cached, path_for
from records import DECODERS
from hashlib import sha256
import pandas as pd
import argparse


def original(groups,output):
    rows=[]
    manifest=[]
    for group in groups:
        record=load(group)
        patch,distance,basis,depth=config(group)
        assert ('libra' in record)==(depth not in (1,13))
        info=dict(group=group,patch=patch,distance=distance,basis=basis,depth=depth,
                  cohort='r13' if depth==13 else 'r01' if depth==1 else 'shared')
        source={**info}
        for kind in ('detectors','votes'):
            path=path_for(group,kind)
            if path.exists():
                source[kind]=sha256(path.read_bytes()).hexdigest()
        manifest.append(source)
        truth=record['truth']
        base=record['base']!=truth
        gate=record['base']!=record['second']
        for name,values in record.items():
            assert values.shape==(50000,) and np.all(values<2)
            if name not in DECODERS:
                continue
            err=values!=truth
            rows.append(dict(**info,method=name,shots=len(err),base_errors=base.sum(),errors=err.sum(),
                             rescued=sum_count(base&~err),spoiled=sum_count(err&~base),calls=gate.sum(),
                             selective=np.where(gate,err,base).sum(),gate_rescues=sum_count(gate&base&~err),
                             gate_spoils=sum_count(gate&err&~base)))
    pd.DataFrame(manifest).to_csv(output/'checksums.csv',index=False)
    frame=pd.DataFrame(rows)
    frame.to_csv(output/'original_groups.csv',index=False)
    aggregate=frame.groupby(['cohort','method'])[frame.columns[7:]].sum()
    aggregate.to_csv(output/'original.csv')
    print(aggregate.loc['shared',['shots','errors','selective','calls']])


def sum_count(values):
    return np.count_nonzero(values)


def paired(groups,output,folder):
    rows=[]
    for group in groups:
        if not cached(folder+'paired',group).exists():
            assert config(group)[3]==50
            continue
        record=load(group)
        bench=read_cache(folder+'paired',group)
        indices=bench['indices']
        match=read_cache('matching',group)
        truth=record['truth'][indices]
        base=match['corr'][indices]!=truth
        depth=config(group)[3]
        options={key:pred[indices] for key,pred in record.items() if key!='truth'}
        options.update({key:match[key][indices] for key in ('corr','mwpm')})
        options.update({key:bench[key] for key in ('gari','lsd','forest','relay') if key in bench})
        if cached(folder+'harmony',group+'-0').exists() and not folder:
            from ensemble_data import load_passes
            votes,times=load_passes(group)
            options.update({'native':votes[0,indices],'vote51':votes[1:,indices].sum(axis=0)>25})
        for name,answer in options.items():
            valid=bench.get(name+'_ok',np.ones(len(answer),bool))
            elapsed=bench.get(name+'_us',np.full(len(answer),np.nan))
            error=answer!=truth
            rows.append(dict(group=group,depth=depth,distance=config(group)[1],method=name,shots=len(answer),
                        failed=sum_count(~valid),valid_errors=sum_count(valid&error),raw_errors=error.sum(),
                        corr_fallback_errors=np.where(valid,error,base).sum(),base_errors=base.sum(),
                        rescued=sum_count(valid&base&~error),spoiled=sum_count(valid&~base&error),
                        mean_us=elapsed.mean(),p50_us=np.median(elapsed),p99_us=np.quantile(elapsed,.99)))
    frame=pd.DataFrame(rows)
    frame.to_csv(output/'paired_groups.csv',index=False)
    summary=frame.groupby(['depth','method'])[frame.columns[4:12]].sum()
    summary.to_csv(output/'paired.csv')
    print(summary[['shots','failed','corr_fallback_errors']])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    prefix='' if args.full else 'smoke/'
    root=RESULTS/prefix/'audit'
    root.mkdir(parents=True,exist_ok=True)
    original(catalog() if args.full else catalog()[:6],root)
    paired(sample_groups('all' if args.full else 'smoke'),root,prefix)
