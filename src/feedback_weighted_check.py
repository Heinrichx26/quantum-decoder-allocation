import ctypes
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_walk_run import HOME, SOURCE, inputs
from series_data import cases
from feedback_other import groups


def run(phase):
    engine = ctypes.CDLL(str(SOURCE/'vendor'/'feedback_weighted_check.dll')).verify
    engine.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*4
    small = phase == 'smoke'
    jobs = [(1,name) for name in cases(phase)]+[(2,name) for name in groups(phase)]
    rows = []
    for collection,name in jobs:
        shape,arrays,owners,raw,truth,samples = inputs(collection,name,25000,60 if small else 500)
        values = np.full((len(truth),7),np.nan)
        status = engine(*shape[:2],len(truth),raw.shape[1],arrays[5].ctypes.data,arrays[-1][8:].ctypes.data,
                        raw[64:].ctypes.data,values.ctypes.data)
        if status:
            raise RuntimeError(name)
        eligible = values[np.isfinite(values[:,0])]
        assert np.isfinite(eligible).all() and (eligible[:,3]<=eligible[:,2]).all()
        assert (eligible[:,3]*eligible[:,4]==0).all()
        rows.append(dict(collection=collection,group=name,sampled=len(truth),eligible=len(eligible),
                         conditional=int(eligible[:,2].sum()),joint=int(eligible[:,3].sum()),
                         flip=int(eligible[:,4].sum()),false_cert=int(eligible[:,3]@eligible[:,4]),
                         truncated=int((eligible[:,1]>1.e-12).sum()),
                         joint_truncated=int(eligible[eligible[:,1]>1.e-12,3].sum())))
    frame = pd.DataFrame(rows)
    frame.to_csv(HOME/('weighted_'+phase)/'certificates.csv',index=False)
    print(frame.groupby('collection').sum(numeric_only=True).to_string())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    run(parser.parse_args().phase)
