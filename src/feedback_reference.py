from argparse import ArgumentParser
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from experiment import config, load
from feedback_other import groups
from feedback_run import inputs, summary
from feedback_stats import HOME
from feedback_walk_run import inputs as set_inputs
from series_run import cases, location
from ticket_run import CORE, design


NAMES = {0: 'plain', 1: 'correlated', 2: 'progressive', 3: 'queue', 33: 'adaptive', 36: 'expanded', 37: 'routed'}
SOURCE = Path(__file__).parent
BINARY = SOURCE / 'vendor' / 'feedback_reference.dll'
DRIVER = ctypes.CDLL(str(BINARY)).reference
DRIVER.argtypes = [ctypes.c_int]*7 + [ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p]*13


def reference(batch, model, order, budget, workers, check):
    shape, arrays, owners, raw, truth, indices = batch
    trace = np.full((len(order),len(truth),16), -1., dtype=np.float64)
    status = DRIVER(*shape,len(truth),raw.shape[1],workers,len(order),11.,budget,
                    *[item.ctypes.data for item in [*arrays,raw,order,trace]],ctypes.c_char_p(model))
    if status:
        raise ValueError(status)
    sent, receipts, bits = trace[:,:,5:8], trace[:,:,9:12], trace[:,:,12:15]
    assert np.array_equal(sent>=0,bits>=0) and np.array_equal(receipts>=0,bits>=0)
    assert np.array_equal(bits[:,:,0]<0,trace[:,:,0]>=budget)
    assert (receipts>=sent).all() and np.isin(bits,[-1,0,1]).all()
    assert ((receipts[:,:,1:]<0) | (receipts[:,:,1:]>=receipts[:,:,:-1])).all()
    assert ((bits[:,:,1:]<0) | (bits[:,:,:-1]>=0)).all()
    assert (trace[:,:,1]>=sent.max(axis=2)).all()
    assert (trace[:,:,1]>=trace[:,:,0]).all()
    for index, method in enumerate(order[:len(NAMES)]):
        first, last = bits[index], bits[-1-index]
        common = (first>=0) & (last>=0)
        if method == 37:
            continue
        if method == 36:
            common[:,2] = False
        assert np.array_equal(first[common], last[common])
        if check and method in (0,1):
            import stim
            from pymatching import Matching
            truth_graph = stim.DetectorErrorModel(model.decode())
            matching = Matching.from_detector_error_model(truth_graph,enable_correlations=bool(method))
            answer = matching.decode_batch(raw[64:],bit_packed_shots=True,enable_correlations=bool(method))[:,0]
            mask = first[:,0]>=0
            assert np.array_equal(answer[mask],first[mask,0])
    for index, method in enumerate(order):
        result = summary(trace[index], truth, budget)
        assert result['wrong'] + result['miss'] == result['failed']
        yield dict(method=NAMES[method], position=index, repeat=index//len(NAMES),
                   limits=(trace[index,:,4]==7).sum(), **result)


def collect(phase):
    small = phase == 'smoke'
    jobs = [(72, group) for group in (cases('smoke') if small else groups('series'))]
    jobs.extend((105, group) for group in design('smoke' if small else 'held'))
    assert {config(name)[1] for chip,name in jobs if chip==105} == {3,5,7}
    np.random.default_rng(77311).shuffle(jobs)
    directory = HOME / ('reference_'+phase)
    directory.mkdir(parents=True,exist_ok=True)
    paths = [Path(__file__), BINARY, SOURCE/'feedback_reference.cpp', SOURCE/'feedback_walk.h',
             SOURCE/'feedback_refinement.h', SOURCE/'external.cpp', SOURCE/'dispatch.hpp']
    protocol = dict(jobs=jobs, period=11, budgets=[11,22,63], methods=NAMES,
                    hashes={item.name: sha256(item.read_bytes()).hexdigest() for item in paths})
    (directory/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    rows = []
    for index, (chip, group) in enumerate(jobs,1):
        if chip==72:
            distance, workers = 5, 2
            batch = set_inputs(1 if small else 2, group, 500 if small else 20000, 500 if small else 2500)
            with np.load(location('sample_00/'+group.split('/',1)[1])) as data:
                model = data['base_dem'].tobytes()
        else:
            distance = config(group)[1]
            workers = CORE[distance]
            shape, arrays, owners, raw, truth, samples = inputs(group,'smoke' if small else 'transfer')
            count = 500 if small else 5000
            batch = shape, arrays, owners, raw[:count+64], truth[:count], samples[:count]
            model = load(group,'detectors')['base_dem'].tobytes()
        random = np.random.default_rng(zlib.crc32(group.encode())+21807)
        for budget in random.permutation(protocol['budgets']):
            first = random.permutation(list(NAMES))
            order = np.ascontiguousarray(np.r_[first,first[::-1]],np.int32)
            for row in reference(batch, model, order, budget, workers, small):
                rows.append(dict(chip=chip, group=group, distance=distance, budget=budget, workers=workers,
                                 start=batch[-1][0], **row))
        if index%10==0 or index==len(jobs):
            pd.DataFrame(rows).to_csv(directory/'outcomes.csv',index=False)
            print(index,'of',len(jobs),flush=True)
    summarize(directory)


def summarize(directory):
    frame = pd.read_csv(directory/'outcomes.csv')
    assert frame.loc[frame.limits>0,'method'].isin(['expanded','adaptive','routed']).all()
    keys = ['chip','distance','workers','budget']
    for _, block in frame.groupby(keys+['group']):
        methods = block.sort_values('position').method.tolist()
        assert methods == methods[::-1] and len(methods)==2*len(NAMES) and set(methods)==set(NAMES.values())
    result = frame.groupby(keys+['method'])[['shots','wrong','miss','failed','busy_us','delay_fail','limits']].sum()
    result['mean_us'] = result.busy_us/result.shots
    result.to_csv(directory/'summary.csv')
    print(result.failed.unstack().to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series','summary'])
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    if options.phase=='summary':
        summarize(HOME/'reference_series')
    else:
        collect(options.phase)
