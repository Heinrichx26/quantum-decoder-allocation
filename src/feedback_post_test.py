from argparse import ArgumentParser
import ctypes
from functools import lru_cache
import numpy as np
import pandas as pd
from feedback_walk_run import inputs, HOME, SOURCE
from feedback_run import inputs as patch_inputs
from series_data import cases
from ticket_run import design


LIBRARY = ctypes.CDLL(str(SOURCE/'vendor'/'feedback_post_test.dll'))
LIBRARY.soft.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*3+[ctypes.c_double]*2+[ctypes.c_int]+[ctypes.c_void_p]*2
LIBRARY.reverse_sum.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_void_p,ctypes.c_void_p]


def verify(count):
    random = np.random.default_rng(24551)
    worst = 0.
    for iteration in range(count):
        size = iteration%10
        matrix = np.exp(random.uniform(-24.,0.,(size,size+2)))
        nodes = tuple(range(size))
        @lru_cache(maxsize=None)
        def exact(subset):
            if not subset:
                return 1.
            first = subset[0]
            remainder = subset[1:]
            return matrix[first,-2:].sum()*exact(remainder)+sum(
                matrix[first,other]*exact(tuple(item for item in remainder if item!=other)) for other in remainder)
        total = exact(nodes)
        output = np.zeros(1+size*size)
        assert LIBRARY.reverse_sum(size,1<<size,0.,matrix.ctypes.data,output.ctypes.data)==0
        assert abs(output[0]/total-1.) < 1.e-12
        marginal = output[1:].reshape(size,size)
        for pos in nodes:
            for dest in range(pos,size):
                reduced = tuple(item for item in nodes if item not in (pos,dest))
                factor = matrix[pos,-2:].sum() if pos==dest else matrix[pos,dest]
                worst = max(worst,abs(factor*exact(reduced)/total-marginal[pos,dest]))
    assert worst<1.e-12
    print('Marginal checks:', count, worst, flush=True)
    return worst


def probe(batch, options, gain=.85, mix=1.):
    shape, arrays, owners, raw, truth, sample = batch
    settings = np.ascontiguousarray(options,np.float64)
    output = np.empty((len(truth),len(settings),8))
    assert settings.shape[1]==6 and raw.flags.c_contiguous
    assert LIBRARY.soft(*shape[:2],len(truth),raw.shape[1],arrays[5].ctypes.data,arrays[-1][8:].ctypes.data,
                        raw[64:].ctypes.data,mix,gain,len(settings),settings.ctypes.data,output.ctypes.data)==0
    assert np.isfinite(output).all() and np.isin(output[:,:,0],[0.,1.]).all() and output[:,:,6].max()<1.e-12
    return output


def run(phase):
    small = phase=='smoke'
    directory = HOME/'dual_check'
    directory.mkdir(parents=True,exist_ok=True)
    count = 30 if small else 2000
    worst = verify(count)
    pd.DataFrame([dict(cases=count,worst=worst)]).to_csv(directory/('post_'+phase+'_checks.csv'),index=False)
    options = [(96,.005,threshold,adjust,192,.001) for threshold in [.02,.1,.25,.5] for adjust in [0,1]]
    selected = [(5,group) for group in cases(phase)]+[(7,group) for group in design(phase) if group.startswith('d7')]
    rows = []
    for distance,group in selected:
        batch = inputs(1,group,20000,500 if small else 4000) if distance==5 else patch_inputs(group,'smoke')
        for mix in ([1.] if small else [0.,1.]):
            output = probe(batch,options,mix=mix)
            for index,params in enumerate(options):
                part = output[:,index]
                rows.append(dict(distance=distance,group=group,mix=mix,threshold=params[2],adjust=params[3],
                                 error=np.mean(part[:,0]!=batch[4]),mean=part[:,1:4].sum(axis=1).mean(),
                                 time95=np.quantile(part[:,1:4].sum(axis=1),.95),marks=part[:,5].mean(),
                                 resolved=part[:,7].mean(),max_defect=part[:,6].max()))
    frame = pd.DataFrame(rows)
    frame.to_csv(directory/('post_'+phase+'.csv'),index=False)
    print(frame.groupby(['distance','mix','threshold','adjust'])[['error','mean','time95','marks','resolved']].mean().round(4).to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot'])
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(parser.parse_args().phase)
