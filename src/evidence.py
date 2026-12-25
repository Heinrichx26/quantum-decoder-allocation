from experiment import cached, read_cache, run, selection, sample_groups, save_npz, load, config, np
from pooling import scores_for


def compile_scores(group,smoke):
    output=cached('smoke/evidence' if smoke else 'evidence',group)
    row=read_cache('ensemble',group)
    alternate=read_cache('alt_score',group)
    disagreement=np.diff(row['dissent'],axis=1,prepend=np.uint8(0))
    nll,times=scores_for(group,disagreement)
    assert np.all((disagreement==0)|(disagreement==1))
    assert np.all((row['base']!=alternate['second'])==row['disagree'])
    relative=nll[1:].T-nll[0,:,None]
    gap=alternate['nll']-nll[0]
    records={'oppose':disagreement,'energy':relative,'other':row['disagree'],'gap':gap.astype(np.float32),
             'base_us':times[0],'times':times[1:].T,'alt_us':alternate['us'],'wrong':row['wrong'],'base':row['base']}
    assert all(np.isfinite(array).all() for array in records.values())
    if smoke:
        records={name:array[:1200] for name,array in records.items()}
    save_npz(output,records)
    return group


def groups_for(part,small):
    return [group for group in sample_groups('smoke' if small else 'all') if selection(group,part).stop!=0]


def acquire(group,part,small=False):
    prefix='smoke/' if small else ''
    entry=(slice(0,800) if part=='train' else slice(800,None)) if small else selection(group,part)
    row=read_cache(prefix+'evidence',group)
    return {name:np.ascontiguousarray(array[entry]) for name,array in row.items()}


if __name__=='__main__':
    run(compile_scores)
