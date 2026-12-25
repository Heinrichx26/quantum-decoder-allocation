from experiment import read_cache, cached, np, load, config, save_npz, run, selection, sample_groups


def load_passes(group,smoke=False):
    if smoke:
        block=read_cache('smoke/harmony',group+'-0')
        return block['votes'],block['us']
    chunks=[read_cache('harmony',group+'-'+str(start)) for start in range(0,52,4)]
    return tuple(np.concatenate([block[key] for block in chunks]) for key in ('votes','us'))


def compile_group(group,smoke):
    prefix='smoke/' if smoke else ''
    output=cached(prefix+'ensemble',group)
    votes,elapsed=load_passes(group,smoke)
    other=read_cache(prefix+'alternate',group)
    record=load(group)
    size=len(other['us'])
    base=votes[0,:size]
    support=(votes[1:,:size]!=base).T.copy().astype(np.uint8)
    dissent=np.cumsum(support,axis=1,dtype=np.uint8)
    base_cost=elapsed[0,:size]
    costs=elapsed[1:,:size].T.copy()
    assert costs.shape==support.shape and np.all(costs>=0)
    expected=record['base'][:size]
    diff=np.count_nonzero(expected!=base)
    assert diff<0.01*size
    arrays={'base':base,'disagree':base!=other['second'],'dissent':dissent,'costs':costs,
            'base_us':base_cost,'other_us':other['us'],'wrong':base!=record['truth'][:size]}
    save_npz(output,arrays)
    return group+' '+str(diff)


def blocks(part,smoke=False,fields=None):
    for group in sample_groups('smoke' if smoke else 'all'):
        entry=selection(group,part) if not smoke else slice(0,300) if part=='train' else slice(300,None)
        if entry.stop==0:
            continue
        with np.load(cached(('smoke/' if smoke else '')+'ensemble',group)) as record:
            yield group,{key:record[key][entry] for key in fields or record.files}


if __name__=='__main__':
    run(compile_group)
