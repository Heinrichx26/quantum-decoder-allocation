from argparse import ArgumentParser
from pathlib import Path
import ctypes
import math
import numpy as np
import pandas as pd
from feedback_walk_verify import exact
from feedback_walk_run import inputs, HOME, SOURCE
from feedback_run import inputs as patch_inputs
from series_data import cases
from ticket_run import design


MODULE = ctypes.CDLL(str(SOURCE/'vendor'/'feedback_rank_test.dll'))
MODULE.rank_audit.argtypes = [ctypes.c_int]*2+[ctypes.c_double]+[ctypes.c_void_p]*2
MODULE.screen.argtypes = [ctypes.c_int]*5+[ctypes.c_void_p]*10+[ctypes.c_double]*2+[ctypes.c_int]+[ctypes.c_void_p]*2


def verify(count):
    random = np.random.default_rng(654051)
    resolved = 0
    for number in range(count):
        size = number % 10
        matrix = np.exp(random.uniform(-30., 0., (size,size+2)))
        if size and number % 4 == 0:
            matrix[0,-1] = matrix[0,-2]
        signed, absolute = exact(matrix)
        for limit, cutoff in [(1 << size, 0.), (int(random.integers(1,60)), random.choice([.001,.01,.05]))]:
            answer = np.empty(4+2*size)
            assert MODULE.rank_audit(size,limit,cutoff,matrix.ctypes.data,answer.ctypes.data)==0
            center, radius, confidence, stable = answer[:4]
            dual = answer[4+size:]
            assert np.all(np.triu(matrix[:,:size],1)*np.outer(dual,dual) <= 1.+1.e-12)
            assert np.all(matrix[:,-2:].sum(axis=1)*dual <= 1.+1.e-12)
            assert abs(signed*math.prod(answer[4:4+size])-center)<=radius+1.e-12
            if stable:
                assert (signed<0)==(center<0)
            if not cutoff:
                assert not radius and math.isclose(confidence,abs(signed)/absolute,abs_tol=1.e-12)
            else:
                resolved += int(stable)
    print('Enumeration:',count,'partial intervals excluding zero:',resolved,flush=True)
    return resolved


def probe(batch, options, gain=.85, mix=1.):
    shape, arrays, owners, raw, truth, sample = batch
    settings = np.ascontiguousarray(options, np.float64)
    output = np.empty((len(truth),2,len(settings),6))
    assert settings.shape[1]==3 and raw.flags.c_contiguous
    assert MODULE.screen(*shape,len(truth),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw[64:]]],
                         mix,gain,len(settings),settings.ctypes.data,output.ctypes.data)==0
    assert np.isfinite(output).all() and np.isin(output[:,:,:,0], [0.,1.]).all()
    return output


def run(small):
    directory = HOME/'dual_check'
    directory.mkdir(parents=True,exist_ok=True)
    name = 'smoke' if small else 'pilot'
    count = 50 if small else 4000
    stable = verify(count)
    pd.DataFrame([dict(cases=count,stable=stable)]).to_csv(directory/(name+'_checks.csv'),index=False)
    options = [(48,.08,1),(64,.02,1),(96,.005,1),(192,.001,1),(512,.0001,1),
               (96,.005,0),(4096,0.,1)]
    selected = [(5,group) for group in cases(name)]+[(7,group) for group in design(name) if group.startswith('d7')]
    rows = []
    for distance,group in selected:
        if distance==5:
            batch = inputs(1,group,20000,500 if small else 4000)
        else:
            batch = patch_inputs(group,'smoke')
        for mix in ([1.] if small else [0.,1.]):
            output = probe(batch,options,mix=mix)
            for stage in range(2):
                for index,(limit,cutoff,sweep) in enumerate(options):
                    part = output[:,stage,index]
                    rows.append(dict(distance=distance,group=group,mix=mix,stage=stage,limit=limit,cutoff=cutoff,
                                     sweep=sweep,error=np.mean(part[:,0]!=batch[4]),mean=part[:,1].mean(),
                                     time95=np.quantile(part[:,1],.95),resolved=part[:,3].mean(),visits=part[:,2].mean()))
    frame = pd.DataFrame(rows)
    frame.to_csv(directory/(name+'.csv'),index=False)
    print(frame.groupby(['distance','mix','stage','limit','sweep'])[['error','mean','time95','resolved','visits']].mean().round(4).to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot'])
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(parser.parse_args().phase=='smoke')
