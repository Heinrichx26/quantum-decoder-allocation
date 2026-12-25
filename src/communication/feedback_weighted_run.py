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
from feedback_policy import HOME
from feedback_run import inputs, summary
from feedback_walk_run import BASELINES, BUDGETS, FIT, inputs as set_inputs, policies
from series_data import cases, location
from ticket_run import CORE, design

SOURCE = Path(__file__).parent
BINARY = SOURCE / 'vendor' / 'feedback_weighted.dll'
DRIVER = ctypes.CDLL(str(BINARY)).weighted
DRIVER.argtypes = [ctypes.c_int]*7 + [ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p]*13 + [ctypes.c_char_p]
REFERENCE = {10:'native', 11:'correlated', 12:'progressive', 33:'adaptive', 36:'expanded', 40:'reduced'}
VARIANTS = {50:'first', 51:'single', 52:'soft', 53:'dense', 54:'sparse', 55:'raw', 56:'managed', 57:'weighted'}


def run_batch(batch, model, methods, order, budget, workers, tables, check, collect=None):
    shape, arrays, owners, raw, truth, samples = batch
    trace = np.full((len(order),len(truth),16), -1., np.float64)
    assert raw.shape[0] == len(truth)+64 and np.all(np.diff(samples)==1)
    assert tables.flags.c_contiguous and tables.dtype == np.uint8
    table_count = 18 if any(68 <= mode <= 79 or mode == 87 for mode in methods) else 6
    if 87 in methods:
        from feedback_portfolio import select_mode
        assert set(select_mode(shape[0], int(budget)) for budget in (11, 22, 63)) <= set(methods)
    assert tables.shape == (table_count,workers,12,budget+1)
    assert sorted(order[:len(methods)]) == sorted(methods) and np.array_equal(order, order[::-1])
    status = DRIVER(*shape, len(truth), raw.shape[1], workers, len(order), 11., budget,
                    *[item.ctypes.data for item in [*arrays,raw,order,tables,trace]], ctypes.c_char_p(model))
    if status:
        raise RuntimeError(status)
    sent, receipt, bits = trace[:,:,5:8], trace[:,:,9:12], trace[:,:,12:15]
    assert np.array_equal(sent>=0,bits>=0) and np.array_equal(receipt>=0,bits>=0)
    assert np.array_equal(bits[:,:,0]<0,trace[:,:,0]>=budget)
    assert np.array_equal(bits[:,:,0]<0,trace[:,:,4]==6)
    assert (receipt>=sent).all() and np.isin(bits,[-1,0,1]).all()
    assert ((receipt[:,:,1:]<0) | (receipt[:,:,1:]>=receipt[:,:,:-1])).all()
    assert ((bits[:,:,1:]<0) | (bits[:,:,:-1]>=0)).all()
    assert (trace[:,:,1]>=sent.max(axis=2)).all() and (trace[:,:,1]>=trace[:,:,0]).all()
    common = {}
    for index, mode in enumerate(order):
        data = trace[index]
        if collect is not None:
            collect.append((int(mode), data.copy()))
        for slot in range(workers):
            owned = np.flatnonzero(data[:,2]==slot)
            assert np.all(np.diff(owned)*11 + data[owned[1:],0]+1.e-5 >= data[owned[:-1],1])
        for stage, values in enumerate(bits[index].T):
            if mode >= 80 or mode == 65 and stage > 0:
                continue
            if (mode in (36,57) or mode>=60) and stage == 2:
                continue
            key = mode
            if mode in BASELINES:
                key = 1
            if (mode in VARIANTS or 60 <= mode < 80) and stage == 0:
                key = 50
            if stage == 1 and mode in (60, 61, 67):
                key = 60
            if stage == 1 and mode in (62, 66) and shape[0] > 80:
                key = 60
            if mode == 36 and stage < 2:
                key = 33
            stored = common.setdefault((key,stage), np.full(len(truth),-1.))
            active = values>=0
            assert np.all((stored[active]<0) | (stored[active]==values[active])), (mode,stage)
            stored[active] = values[active]
        if check and mode in (10,11) and index<len(methods):
            import stim
            from pymatching import Matching
            correlated = mode == 11
            graph = Matching.from_detector_error_model(stim.DetectorErrorModel(model.decode()), enable_correlations=correlated)
            answer = graph.decode_batch(raw[64:], bit_packed_shots=True, enable_correlations=correlated)[:,0]
            active = bits[index,:,0]>=0
            assert np.array_equal(answer[active],bits[index,active,0])
        if mode == 87:
            from feedback_portfolio import select_mode
            selected = select_mode(shape[0], budget)
            matches = np.flatnonzero(order == selected)
            assert len(matches) >= 1
            references = trace[matches, :, 12:15]
            for reference_bits in references:
                shared = (bits[index] >= 0) & (reference_bits >= 0)
                assert np.array_equal(bits[index][shared], reference_bits[shared])
        result = summary(data,truth,budget)
        assert result['wrong']+result['miss']==result['failed']
        state = data[:,4]
        if mode>=30:
            result.update(resolved=np.isin(state,[1,3]).sum(),fixed=0)
        review_stage = receipt[index,:,1 if 60 <= mode < 80 else 2]
        reviewed = (state >= 8) & (review_stage >= 0) & (review_stage <= budget)
        yield dict(method=methods[mode], position=index, repeat=index//len(methods), limits=(state==7).sum(),
                   review=(state>=8).sum(), reviewed=reviewed.sum(), updates=(receipt[index,:,2]>=0).sum(),
                   joins=np.maximum(data[:,3],0.).sum() if mode>=80 else 0.,
                   visits=np.maximum(data[:,8],0.).sum(), service99=np.quantile(data[:,1]-data[:,0],.99), **result)


def record(collection, name, phase):
    if collection < 3:
        start,count = {'smoke':(500,500), 'pilot':(20000,2000), 'series':(25000,2500)}[phase]
        batch = set_inputs(collection,name,start,count)
        source = name if collection == 1 else 'sample_00/'+name.split('/',1)[1]
        with np.load(location(source)) as data:
            model = data['base_dem'].tobytes()
        return batch,model,5,2
    distance = config(name)[1]
    shape,arrays,owners,raw,truth,samples = inputs(name,'transfer' if phase=='series' else 'smoke')
    start,count = (5000,5000) if phase=='series' else (0,500 if phase=='smoke' else 2000)
    subset = slice(start,start+count)
    batch = shape,arrays,owners,raw[start:start+count+64],truth[subset],samples[subset]
    return batch,load(name,'detectors')['base_dem'].tobytes(),distance,CORE[distance]


def collect(phase):
    jobs = [(1,name) for name in cases(phase)]
    if phase!='pilot':
        jobs += [(2,name) for name in groups(phase)]
    jobs += [(3,name) for name in design('held' if phase=='series' else phase)]
    np.random.default_rng(45181).shuffle(jobs)
    directory = HOME / ('weighted_'+phase)
    directory.mkdir(parents=True,exist_ok=True)
    tables = {(workers,point):policies(point,workers)
              for workers in sorted({2,*CORE.values()}) for point in BUDGETS}
    sources = ['feedback_weighted.cpp','feedback_weighted.h','feedback_dual.h','feedback_post.h','feedback_refinement.h',
               'feedback_reduce.h','feedback_run.py','feedback_walk_run.py','feedback_walk.h','feedback_policy.py',
               'external.cpp','windows.cpp','path_table.h','build.py']
    paths = [Path(__file__), BINARY, FIT, HOME/'calibrate'/'observations.npz', *[SOURCE/name for name in sources]]
    protocols = {72:{**BASELINES,**REFERENCE,**VARIANTS},105:{1:'prefix',2:'queue',**REFERENCE,**VARIANTS}}
    protocol = dict(jobs=jobs, period=11, budgets=BUDGETS, methods=protocols, workers={72:2,105:CORE},
                    hashes={item.name:sha256(item.read_bytes()).hexdigest() for item in paths})
    (directory/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    rows = []
    for index,(collection,group) in enumerate(jobs,1):
        batch,model,distance,workers = record(collection,group,phase)
        chip = 105 if collection==3 else 72
        rng = np.random.default_rng(17291+collection+zlib.crc32(group.encode()))
        methods = protocols[chip]
        for point in rng.permutation(BUDGETS):
            first = rng.permutation(list(methods))
            order = np.ascontiguousarray(np.r_[first,first[::-1]],np.int32)
            for result in run_batch(batch,model,methods,order,point,workers,tables[workers,point],phase=='smoke'):
                rows.append(dict(collection=collection, chip=chip, group=group, distance=distance, budget=point,
                                 workers=workers, start=batch[-1][0], **result))
        if index%5==0 or index==len(jobs):
            pd.DataFrame(rows).to_csv(directory/'outcomes.csv',index=False)
            print('Collected',index,'of',len(jobs),flush=True)
    frame = pd.DataFrame(rows)
    result = frame.groupby(['collection','distance','budget','method'])[['shots','failed','wrong','miss','busy_us','delay_fail','limits']].sum()
    result['mean_us'] = result.busy_us/result.shots
    result.to_csv(directory/'summary.csv')
    print(result.failed.unstack().to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot','series'])
    if not __debug__:
        raise RuntimeError('Enable measurement assertions')
    collect(parser.parse_args().phase)
