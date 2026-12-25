from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_stats import HOME, weights


MATCHING = ['prefix','queue','plain','conditional','fixed','guard','one']
NATIVE = ['native','correlated','progressive']
PREVIOUS = ['adaptive','expanded','reduced']
VARIANTS = ['first','single','soft','dense','sparse','raw','managed','weighted']
RIVALS = dict(matching=MATCHING, native=NATIVE, previous=PREVIOUS, combined=MATCHING+NATIVE+PREVIOUS,
              **{name:[name] for name in VARIANTS[:-1]})


def validate(directory, phase):
    protocol = json.loads((directory/'protocol.json').read_text())
    data = pd.read_csv(directory/'outcomes.csv')
    assert (data.failed==data.wrong+data.miss).all()
    assert (data.shots>=data.failed).all() and (data.expired<=data.miss).all()
    assert set(map(tuple,protocol['jobs']))==set(zip(data.collection,data.group))
    assert not data.duplicated(['collection','group','method','budget','repeat']).any()
    for (chip,name), block in data.groupby(['chip','collection']):
        methods = set(protocol['methods'][str(chip)].values())
        assert methods==set(block.method)
        expected = 500 if phase=='smoke' else (2500 if chip==72 else 5000)
        assert block.shots.eq(expected).all()
        assert block.groupby('group').start.nunique().eq(1).all()
        assert block.groupby('group').size().eq(len(methods)*2*len(protocol['budgets'])).all()
        for _, batch in block.groupby(['group','budget']):
            series = batch.sort_values('position').method.tolist()
            assert series==series[::-1] and set(series)==methods and len(series)==2*len(methods)
    data['unit'] = data.group.str.split('/').str[0]
    data['half'] = data.wrong+.5*data.miss
    return data


def contrast(block, key, length, trials):
    collection,distance,budget = key
    denominator = block[block.method=='weighted'].shots.sum()
    units = block.unit.nunique()
    sample = weights(units,length=length,trials=trials) if units>=8 and collection<3 else None
    for metric in ('failed','half','delay_fail','serial_fail','latch_fail','wrong','miss'):
        matrix = block.pivot_table(index='unit',columns='method',values=metric,aggfunc='sum')
        assert matrix.notna().all().all()
        totals = matrix.sum()
        estimates = sample @ matrix.to_numpy() if sample is not None else None
        for comparison, names in {**RIVALS,'marginal_effect':['single']}.items():
            names = [name for name in names if name in totals]
            best = totals[names].idxmin()
            baseline = totals[best]
            method = 'soft' if comparison=='marginal_effect' else 'weighted'
            proposed = totals[method]
            delta = baseline-proposed
            lower,upper = np.nan,np.nan
            if estimates is not None:
                boot = estimates[:,matrix.columns.get_indexer(names)].min(axis=1)-estimates[:,matrix.columns.get_loc(method)]
                lower,upper = np.quantile(1000*boot/denominator,[.025,.975])
            yield dict(collection=collection,distance=distance,budget=budget,metric=metric,length=length,
                       replications=trials if sample is not None else 0,units=units,requests=denominator,comparison=comparison,
                       best=best,method=method,baseline=baseline,proposed=proposed,delta=delta,relative=100*delta/baseline if baseline else np.nan,
                       gain=1000*delta/denominator,lower=lower,upper=upper)


def summarize(phase):
    directory = HOME/('weighted_'+phase)
    data = validate(directory,phase)
    keys = ['collection','distance','budget']
    trials = 50 if phase=='smoke' else 20000
    rows = []
    for key,block in data.groupby(keys):
        for length in ([4] if key[0]==3 else [1,2,4,8]):
            rows.extend(contrast(block,key,length,trials))
    result = pd.DataFrame(rows)
    result.to_csv(directory/'contrasts.csv',index=False)
    aggregate = data.groupby(keys+['method'])[['shots','wrong','miss','failed','expired','review','reviewed','busy_us','correlated',
                                              'local','resolved','limits','latch_fail','delay_fail','serial_fail','half']].sum()
    aggregate['mean_us'] = aggregate.busy_us/aggregate.shots
    aggregate.to_csv(directory/'aggregate.csv')
    summary = result.query('length==4 and metric=="failed" and comparison=="combined"')
    print(summary[keys+['best','baseline','proposed','relative','gain','lower','upper']].round(3).to_string(index=False))
    paths = [directory/name for name in ['protocol.json','outcomes.csv','contrasts.csv','aggregate.csv']]+[Path(__file__)]
    hashes = {item.name:sha256(item.read_bytes()).hexdigest() for item in paths}
    (directory/'checksums.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    summarize(parser.parse_args().phase)
