from argparse import ArgumentParser
from hashlib import sha256
from experiment import RESULTS, config, sample_groups, cached, selection, split, load, np, path_for
import pandas as pd


def check_timings(stage):
    records=[]
    for group in sample_groups('smoke' if stage=='smoke' else 'all'):
        truth=load(group)['truth']
        part=split(group)
        held=np.arange(len(truth))[selection(group,'test' if part=='familiar' else part)]
        traces={}
        for key in ('layered','contest','receipt'):
            with np.load(cached('service/'+stage+'/'+key,group)) as trial:
                count=int(trial['calibration']) if key=='layered' else 0
                indices=trial['shot'][count:]
                assert np.array_equal(trial['truth'][count:],truth[indices])
                assert np.all(np.isin(indices,held)) and len(np.unique(indices))==len(indices)
                assert np.all(np.diff(indices)==1)
                if key!='layered':
                    assert not np.intersect1d(indices,trial['calibration']).size
                if key=='receipt':
                    assert set(np.unique(trial['order'],return_counts=True)[1])=={2}
                    assert np.array_equal(trial['order'][:5],trial['order'][9:4:-1])
                traces[key]=indices
                records.append(dict(group=group,part=part,rounds=config(group)[3],test=key,first=indices[0],
                    last=indices[-1],unique=len(indices),runs=2 if key=='receipt' else 1))
        assert np.array_equal(traces['layered'],traces['receipt'])
        assert not np.intersect1d(traces['layered'],traces['contest']).size
    return pd.DataFrame(records)


def check_duration(stage):
    folder=RESULTS/'duration'/stage
    blocks=pd.read_csv(folder/'blocks.csv')
    assert blocks.rounds.eq(70).all() and not blocks.duplicated(['group','start']).any()
    main=sample_groups('all')
    assert not set(main).intersection(blocks.group)
    rows=[]
    for group,part in blocks.groupby('group'):
        with np.load(cached('duration/'+stage,group)) as results:
            index=results['shot']
            assert len(index)==part.shots.sum() and np.all(np.diff(index)==1)
            raw=load(group)
            truth=raw['truth'][index]
            for name in ('harmony','libra','joint','union','five','base'):
                if name in ('harmony','libra'):
                    assert np.array_equal(results[name],raw[name][index])
                assert np.count_nonzero(results[name]!=truth)==part[name].sum()
            assert np.all(results['joint_base_only']<=results['joint_fallback'])
            rows.append(dict(group=group,first=index[0],last=index[-1],shots=len(index),
                detectors=sha256(path_for(group,'detectors').read_bytes()).hexdigest(),
                votes=sha256(path_for(group).read_bytes()).hexdigest()))
    return pd.DataFrame(rows)


def collect(stage):
    comparisons=[]
    inputs={}
    def read(folder,file):
        path=RESULTS/folder/stage/(file+'.csv')
        key=path.relative_to(RESULTS).as_posix()
        inputs[key]=sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path).assign(source=key)
    def add(dataset,regime,row,method,ref,shots,ours,base,unique=None,miss=0,ref_miss=0,unit='contiguous blocks'):
        assert 0<=miss<=ours<=shots and 0<=ref_miss<=base<=shots
        assert base-ours==row.net
        if hasattr(row,'rescues') and np.isfinite(row.rescues):
            assert row.rescues-row.harms==row.net
        comparisons.append(dict(dataset=dataset,regime=regime,method=method,reference=ref,
            unique=int(shots if unique is None else unique),requests=int(shots),failed=int(ours),baseline=int(base),
            wrong=int(ours-miss),ref_wrong=int(base-ref_miss),miss=int(miss),ref_miss=int(ref_miss),
            net=int(row.net),net_pp=100*row.net/shots,ref_unresolved=getattr(row,'unresolved',np.nan),
            decoder_sec=getattr(row,'work_sec',np.nan),ref_sec=getattr(row,'ref_sec',getattr(row,'ref_work_sec',np.nan)),
            low=getattr(row,'low',np.nan),high=getattr(row,'high',np.nan),resampling=unit,source=row.source))
    frame=read('benchmark','intervals')
    pooled=frame.query('scope=="pooled" and block==block.max()')
    for row in pooled.itertuples():
        if row.method in ('bounded17','bounded5') and row.reference in ('libra','harmony','native'):
            add('willow','published predictions' if row.reference!='native' else 'local matching',row,
                row.method,row.reference,row.shots,row.errors,row.baseline)
    for row in read('benchmark','support_effect').query('scope=="all"').itertuples():
        add('willow','same candidates',row,'bounded'+str(row.count),'union'+str(row.count),row.shots,row.errors,row.baseline)
    if stage=='held':
        paired=read('benchmark','paired_totals').query('comparison=="bounded17"').copy()
        paired['net']=paired.including_fallback-paired.comparison_errors
        assert len(paired)==5 and paired.method.is_unique
        for row in paired.itertuples():
            add('willow','paired subset with fallback',row,row.comparison,row.method,row.shots,
                row.comparison_errors,row.including_fallback,unit='none')
    plans=read('benchmark','ensemble_matched_plan')
    for row in read('benchmark','ensemble_matched').query('scope=="all"').itertuples():
        chosen=plans[plans['count']==row.count]
        free=chosen[chosen.rule=='free']
        budget=chosen[chosen.rule=='budget']
        assert free.shots.sum()==row.shots and free.errors.sum()==row.group_min and free.ours.sum()==row.ours
        assert np.isclose((budget.errors*budget.share).sum(),row.optimal_errors)
        assert np.isclose(row.dual,row.optimal_errors) and row.calls<=row.shots*row.count+1e-5
        add('willow','post hoc per configuration',row,'bounded'+str(row.count),'matching portfolios',
            row.shots,row.ours,row.group_min,unit='none')
    for dataset,folder,file in [('sycamore','transfer','sycamore_stats'),('willow70','duration','paired'),
                                ('willow','transfer','willow_stats'),('stim','scaling','paired')]:
        data=read(folder,file)
        if 'block' in data:
            data=data[data.block==data.block.max()]
        for row in data.query('scope=="all"').itertuples():
            label='single-prior check' if dataset=='willow' else 'fixed protocol'
            add(dataset,label,row,getattr(row,'method','joint'),row.reference,row.shots,row.errors,row.baseline,
                unit='shots within configurations' if dataset=='stim' else 'contiguous blocks')
    times=read('service','layered_intervals')
    for row in times.query('scope=="all" and load=="isolated"').itertuples():
        add('willow','isolated completion',row,row.method,row.reference,row.shots,row.errors,row.baseline,unit='configuration')
    controlled=read('service','clustered').query('scope=="all" and mode=="served"')
    for row in controlled.itertuples():
        assert row.failed==row.wrong+row.miss and row.baseline==row.ref_wrong+row.ref_miss
        add('willow',row.suite,row,row.method,row.reference,row.requests,row.failed,row.baseline,
            unique=row.unique_shots,miss=row.miss,ref_miss=row.ref_miss,unit='configuration with repeats')
    for row in read('service','contest_stats').query('scope=="all"').itertuples():
        add('willow','deadline at producer',row,'five',row.reference,row.shots,row.failed,row.baseline,
            miss=row.miss,ref_miss=row.ref_miss,unit='configuration')
    for row in read('service','receipt_stats').query('scope=="all"').itertuples():
        assert row.requests==2*row.unique and row.failed==row.miss+row.wrong and row.ref_failed==row.ref_miss+row.ref_wrong
        add('willow','deadline at receiver',row,'five',row.reference,row.requests,row.failed,row.ref_failed,
            unique=row.unique,miss=row.miss,ref_miss=row.ref_miss,unit='configuration with repeats')
    return pd.DataFrame(comparisons),pd.DataFrame(list(inputs.items()),columns=['source','sha256'])


def run(stage):
    traces=check_timings(stage)
    extra=check_duration(stage)
    frame,sources=collect(stage)
    if stage=='held':
        assert traces.groupby('test')['unique'].sum().eq(70000).all() and extra.shots.sum()==112000
        assert len(extra)==28 and frame.query('regime=="published predictions"')['unique'].eq(2380000).all()
        assert len(frame.query('regime=="published predictions"'))==4
    folder=RESULTS/'audit'/stage
    folder.mkdir(parents=True,exist_ok=True)
    for name,content in [('timing_samples',traces),('duration_samples',extra),('comparisons',frame),('sources',sources)]:
        content.to_csv(folder/(name+'.csv'),index=False)
    print(frame.groupby(['dataset','regime']).size().to_string())
    print(len(sources),'tables checked')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
