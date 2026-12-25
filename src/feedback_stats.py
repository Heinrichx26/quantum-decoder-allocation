from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd


HOME = Path(__file__).resolve().parents[1] / 'results' / 'feedback'
SEED = 83405


def weights(count, length=4, trials=20000, seed=SEED):
    starts = np.random.default_rng(seed).integers(count, size=(trials, (count+length-1)//length))
    sample = ((starts[:,:,None]+np.arange(length))%count).reshape(trials,-1)[:,:count]
    design = np.zeros((trials,count),dtype=float)
    np.add.at(design,(np.arange(trials)[:,None],sample),1)
    assert np.all(design.sum(axis=1)==count)
    return design


def crossing(stage, smoke):
    frame = pd.read_csv(HOME/'attribution'/(stage+'.csv'))
    assert (frame.gain==frame.direct-frame.timing).all()
    gains = frame.pivot(index='sample', columns='deadline', values='gain')
    grid = gains.columns.to_numpy()
    combined = gains.sum(axis=0).to_numpy()
    positive = grid[combined>0].min()
    negative = grid[combined<=0].max()
    assert positive>negative
    print(stage,'crossover',positive,'last nonpositive',negative)
    if stage=='series':
        rows = []
        for length in (1,2,4,8):
            design = weights(len(gains),length,50 if smoke else 20000)
            for batch in np.array_split(design,max(1,len(design)//1000)):
                sampled = batch @ gains.to_numpy(float)
                assert (sampled[:,0]<0).all() and (sampled[:,-1]>0).all()
                low = grid[np.argmax(sampled>0,axis=1)]
                high = grid[len(grid)-np.argmax(sampled[:,::-1]<=0,axis=1)]
                rows.extend(zip([length]*len(batch),low,high))
        result = pd.DataFrame(rows,columns=['length','first','sustained'])
        bounds = result.groupby('length').quantile([.025,.5,.975]).reset_index()
        print(bounds.to_string(index=False))
        if not smoke:
            bounds.rename(columns={'level_1':'quantile'}).to_csv(HOME/'crossings.csv',index=False)
    return positive


def report(phase, smoke=False):
    external = phase.startswith('external_')
    transfer = phase=='transfer'
    data = pd.read_csv(HOME/phase/'outcomes.csv')
    if external:
        data['workers']=2
        assert data.groupby('budget').deadline.nunique().eq(1).all()
        assert (data.deadline - data.budget).eq(3).all()
    data['unit'] = data.group if transfer else data.group.str.split('/').str[0]
    metrics = ['shots','wrong','miss','failed','busy_us','expired','local']
    metrics += ['serial','first_only','last_only','events'] if external else [
        'zero_fill','delay_fail','serial_fail','latch_fail','final_fail','correlated']
    assert (data.failed==data.wrong+data.miss).all() and (data.miss>=data.expired).all()
    assert not data.duplicated(['group','workers','budget','method','repeat']).any()
    by_job = data.groupby(['group','workers','budget'])
    size = data.method.nunique()
    assert by_job.size().eq(2*size).all() and by_job.shots.nunique().eq(1).all()
    assert data.groupby(['group','workers','budget','method']).position.sum().eq(2*size-1).all()
    keys = ['workers','budget','method']
    table = data.groupby(keys)[metrics].sum().reset_index()
    if external:
        table.insert(1, 'deadline', table.budget.map(data.groupby('budget').deadline.first()))
    table['busy_mean'] = table.busy_us/table.shots
    table['fraction'] = table.failed/table.shots
    print(phase,table.pivot(index=keys[:2],columns='method',values='failed').to_string())
    if not smoke:
        table.to_csv(HOME/phase/'totals.csv',index=False)
    if transfer:
        return
    estimates = []
    for (workers,budget),sample in data.groupby(keys[:2]):
        matrix = sample.groupby(['unit','method']).failed.sum().unstack()
        assert not matrix.isna().any().any()
        if not smoke:
            assert len(matrix)==(34 if external else 16)
        design = weights(len(matrix),4,50 if smoke else 20000)
        for target in ('lookahead','guard'):
            if target not in matrix:
                continue
            for method in matrix.columns:
                if target==method:
                    continue
                saving = (matrix[method]-matrix[target]).to_numpy(float)
                total = int(saving.sum())
                low,high = np.quantile(design @ saving,[.025,.975])
                diff = sample[sample.method==method].groupby('repeat').failed.sum()-sample[sample.method==target].groupby('repeat').failed.sum()
                assert diff.sum()==total
                estimates.append(dict(workers=workers,budget=budget,policy=target,baseline=method,
                    gain=total,low=low,high=high,positive=(saving>0).sum(),samples=len(saving),
                    first=diff[0],reverse=diff[1],fraction=total/matrix[method].sum()))
    intervals = pd.DataFrame(estimates)
    if external:
        intervals.insert(1, 'deadline', intervals.budget.map(data.groupby('budget').deadline.first()))
    if not smoke:
        intervals.to_csv(HOME/phase/'intervals.csv',index=False)


def compact(phase):
    source = HOME/('compact_'+phase)
    data = pd.read_csv(source/'outcomes.csv')
    smoke = phase=='smoke'
    assert (data.failed==data.wrong+data.miss).all()
    assert len(data)==(120 if smoke else 3000)
    assert data.groupby(['collection','group','deadline','method']).position.sum().eq(9).all()
    assert not data.duplicated(['collection','group','deadline','method','repeat']).any()
    assert (data.deadline-data.budget).eq(3*(data.collection==2)).all()
    data['unit'] = data.group.str.split('/').str[0]
    totals = data.groupby(['collection','deadline','budget','method'])[
        ['shots','failed','wrong','miss','busy_us','expired','local']].sum().reset_index()
    totals['mean_busy'] = totals.busy_us/totals.shots
    print(totals.pivot(index=['collection','deadline'],columns='method',values='failed').to_string())
    rows = []
    for (collection,deadline),part in data.groupby(['collection','deadline']):
        samples = part.groupby(['unit','method']).failed.sum().unstack()
        design = weights(len(samples),4,100 if smoke else 20000)
        assert not samples.isna().any().any()
        for baseline in ['queue','guard','plain','conditional']:
            differences = samples[baseline]-samples.fixed
            low,high = np.quantile(design @ differences.to_numpy(),[.025,.975])
            rows.append(dict(collection=collection,deadline=deadline,budget=part.budget.iloc[0],baseline=baseline,
                gain=differences.sum(),low=low,high=high,positive=(differences>0).sum(),count=len(samples)))
    if not smoke:
        assert totals[totals.collection==1].shots.eq(640000).all()
        assert totals[totals.collection==2].shots.eq(680000).all()
        totals.to_csv(source/'totals.csv',index=False)
        pd.DataFrame(rows).to_csv(source/'intervals.csv',index=False)


def check_project():
    pilot = crossing('pilot',False)
    target = crossing('series',False)
    assert (pilot,target)==(35.4,37.5)
    for phase in ('series','load','transfer','guard_series','external_series'):
        report(phase)
    main = pd.read_csv(HOME/'series'/'totals.csv').set_index(['workers','budget','method'])
    assert main.shots.eq(640000).all()
    assert main.loc[(2,11,'lookahead'),'failed']==62096
    assert main.loc[(2,11,'queue'),'failed']==88728
    assert main.loc[(2,11,'prefix'),'failed']==68212
    second = pd.read_csv(HOME/'external_series'/'totals.csv')
    assert second.shots.eq(680000).all()
    common = pd.read_csv(HOME/'common'/'series.csv')
    assert (common.wrong+common.miss==common.failed).all()
    assert common.groupby(['workers','budget','method']).shots.sum().eq(3200000).all()
    compact('series')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','partial','all'])
    choice = parser.parse_args().phase
    if choice=='smoke':
        compact('smoke')
        report('external_smoke',True)
        report('guard_smoke',True)
        crossing('series',True)
    elif choice=='partial':
        crossing('pilot',False)
        crossing('series',False)
        for phase in ('series','load','transfer'):
            report(phase)
    else:
        check_project()
