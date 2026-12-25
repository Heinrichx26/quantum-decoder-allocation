from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
import zlib

import numpy as np
import pandas as pd

from feedback_reference import SOURCE, DRIVER, HOME, CORE, config, design, inputs, load, summary


NAMES = {3:'queue', 33:'adaptive', 40:'reduced', 43:'review'}
BINARY = SOURCE/'vendor'/'feedback_reduced.dll'
RUN = ctypes.CDLL(str(BINARY)).reference
RUN.argtypes = DRIVER.argtypes


def collect(phase):
    small = phase=='smoke'
    folder = HOME/('reduced_'+phase)
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [name for name in design('smoke' if small else 'held') if config(name)[1]==7]
    sources = [SOURCE/item for item in ['feedback_reduced.cpp','feedback_reduce.h','feedback_walk.h','feedback_refinement.h']]
    hashes = {item.name:sha256(item.read_bytes()).hexdigest() for item in [Path(__file__),BINARY,*sources]}
    (folder/'protocol.json').write_text(json.dumps(dict(jobs=jobs, hashes=hashes, period=11, methods=NAMES),indent=2))
    rows = []
    for group in jobs:
        shape, arrays, owners, raw, truth, samples = inputs(group, 'smoke' if small else 'transfer')
        start, count = (0,500) if small else (5000,5000)
        target = truth[start:start+count]
        assert len(target)==count
        records = raw[start:start+count+64].copy()
        model = load(group,'detectors')['base_dem'].tobytes()
        generator = np.random.default_rng(162511+zlib.crc32(group.encode()))
        for budget in generator.permutation([11,22,63]):
            for repeat in range(1 if small else 3):
                first = generator.permutation(list(NAMES))
                order = np.ascontiguousarray(np.r_[first,first[::-1]],np.int32)
                trace = np.full((len(order),count,16), -1., dtype=np.float64)
                status = RUN(*shape,count,records.shape[1],CORE[7],len(order),11.,budget,
                             *[item.ctypes.data for item in [*arrays,records,order,trace]],ctypes.c_char_p(model))
                assert status==0
                sent, received, bits = trace[:,:,5:8], trace[:,:,9:12], trace[:,:,12:15]
                assert np.array_equal(sent>=0,bits>=0) and np.array_equal(received>=0,bits>=0)
                assert np.array_equal(bits[:,:,0]<0,trace[:,:,0]>=budget)
                assert (received>=sent).all() and np.isin(bits,[-1,0,1]).all()
                assert ((received[:,:,1:]<0) | (received[:,:,1:]>=received[:,:,:-1])).all()
                assert ((bits[:,:,1:]<0) | (bits[:,:,:-1]>=0)).all()
                early = bits[order>=40,:,0]
                assert not ((early.max(axis=0)==1)&(early==0).any(axis=0)).any()
                for position,mode in enumerate(order):
                    row = summary(trace[position],target,budget)
                    rows.append(dict(group=group, budget=budget, block=repeat, position=position,
                                     start=samples[start], method=NAMES[mode], **row))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'outcomes.csv',index=False)
    result = table.groupby(['budget','method'])[['shots','wrong','miss','failed','busy_us']].sum()
    result.to_csv(folder/'summary.csv')
    print(result.to_string())


if __name__=='__main__':
    from pathlib import Path
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable assertions for collection')
    collect(parser.parse_args().phase)
