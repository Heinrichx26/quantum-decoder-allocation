from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import ctypes
import json
import platform
import zlib

from experiment import config, np, load, cached, save_npz
import pandas as pd
from series_run import cases, location, prepare
from feedback_policy import HOME, METHODS, compile_policy
from ticket_run import CORE, design, samples
from stream_trace import prepare as prepare_transfer


SOURCE = Path(__file__).parent
BINARY = SOURCE / 'vendor' / 'feedback.dll'
DISPATCH = ctypes.CDLL(str(BINARY)).feedback
DISPATCH.argtypes = [ctypes.c_int]*7 + [ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p]*13
PRIMARY = [1, 2, 9, 20, 21, 22, 24, 25]
DEADLINES = [11, 22, 33, 46, 63, 80]


def inputs(group, phase):
    if group.startswith('sample'):
        with np.load(location(group)) as record:
            size, arrays, owners = prepare(record)
            packed, truth = record['detection_events'], record['truth']
        with np.load(location('sample_00/'+group.split('/', 1)[1])) as warm:
            first = warm['detection_events'][:64]
        start = 64 if phase == 'smoke' else 0
        count = {'smoke': 2000, 'calibrate': 10000, 'pilot': 8000, 'series': 10000,
                 'load': 10000, 'cost': 10000, 'audit': 10000}[phase]
        if phase == 'pilot':
            start = 10000
        index = np.arange(start, start+count)
    else:
        packed, size, arrays, owners = prepare_transfer(group, 1)
        truth = load(group)['truth']
        index = samples(group, 'held')
        if phase == 'smoke':
            index = np.arange(2000, 4000)
        first = packed[index[0]-64:index[0]] if index[0] else packed[-64:]
    raw = np.ascontiguousarray(np.vstack([first, packed[index]]))
    return size, arrays, owners, raw, truth[index], index


def replay(batch, order, budget=0, period=11, workers=2, tables=None):
    size, arrays, owners, raw, truth, index = batch
    order = np.ascontiguousarray(order, np.int32)
    if tables is None:
        assert max(order) < 20
        tables = np.zeros(1, np.uint8)
    assert set(order) <= set(METHODS) and 0 < len(index) < (1 << 27)
    trace = np.full((len(order), len(index), 16), -1., np.float64)
    status = DISPATCH(*size, len(index), raw.shape[1], workers, len(order), period, budget,
                      *[item.ctypes.data for item in [*arrays, raw, order, tables, trace]])
    if status:
        raise RuntimeError(status)
    sent, receipt, bits = trace[:, :, 5:8], trace[:, :, 9:12], trace[:, :, 12:15]
    assert np.array_equal(sent >= 0, bits >= 0) and np.array_equal(sent >= 0, receipt >= 0)
    assert (receipt >= sent).all() and np.isin(bits, [-1, 0, 1]).all()
    assert (trace[:, :, 0] >= 0).all() and (trace[:, :, 1] >= sent.max(axis=2)).all()
    assert (trace[:, :, 1] >= trace[:, :, 0]).all()
    assert np.all((bits[:, :, 0] < 0) == (trace[:, :, 4] == 6))
    if budget:
        assert np.array_equal(trace[:, :, 0] >= budget, trace[:, :, 4] == 6)
    for trial, mode in enumerate(order):
        for slot in range(workers):
            owned = np.flatnonzero(trace[trial, :, 2] == slot)
            assert (np.diff(owned)*period + trace[trial, owned[1:], 0] + 1.e-5 >=
                    trace[trial, owned[:-1], 1]).all()
        if mode != 10:
            times = receipt[trial]
            assert ((times[:, 1:] < 0) | (times[:, 1:] >= times[:, :-1])).all()
    return trace


def observe(batch, trace):
    raw, truth = batch[3:5]
    n_events = np.unpackbits(raw[64:], axis=1).sum(axis=1)
    records = []
    for part in trace:
        assert (part[:, 12:15] >= 0).all()
        duration = np.diff(part[:, [0,5,6,1]], axis=1)
        records.append(np.column_stack([duration, part[:, 12:15] != truth[:, None], n_events]))
    return np.vstack(records)


def summary(trace, truth, budget):
    times = trace[:, 9:12]
    labels = trace[:, 12:15]
    def decision(delay, spacing):
        seen = np.full(len(truth), -1.)
        finish = np.zeros(len(truth))
        for depth in range(3):
            present = times[:, depth] >= 0
            finish = np.where(present, np.maximum(finish, times[:, depth])+spacing, finish)
            seen = np.where(present & (finish+delay <= budget), labels[:, depth], seen)
        return seen
    bit = decision(0., 0.)
    missing = (bit < 0).sum()
    failed = (bit != truth).sum()
    first = times[:, 0]
    last = times.max(axis=1)
    final = np.where(times[:,2]>=0, labels[:,2], np.where(times[:,1]>=0, labels[:,1], labels[:,0]))
    return dict(shots=len(truth), wrong=failed-missing, miss=missing, failed=failed,
                busy_us=(trace[:, 1]-trace[:, 0]).sum(), expired=(trace[:, 4]==6).sum(),
                correlated=(times[:, 1]>=0).sum(), local=(times[:, 2]>=0).sum(),
                resolved=(trace[:, 4]==4).sum(), fixed=(trace[:, 4]==2).sum(),
                zero_fill=(np.where(bit<0, 0, bit)!=truth).sum(),
                delay_fail=(decision(3.0340032, 0.)!=truth).sum(),
                serial_fail=(decision(0., 3.0340032)!=truth).sum(),
                latch_fail=((first<0)|(first>budget)|(labels[:,0]!=truth)).sum(),
                final_fail=((last<0)|(last>budget)|(final!=truth)).sum())


def calibration(smoke):
    folder = HOME / ('smoke' if smoke else 'calibrate')
    folder.mkdir(exist_ok=True, parents=True)
    groups = cases('smoke' if smoke else 'pilot')
    records = []
    for group in groups:
        batch = inputs(group, 'smoke' if smoke else 'calibrate')
        trace = replay(batch, [5,5])
        records.append(observe(batch, trace))
    observations = np.vstack(records)
    print('Calibration:', observations.shape, 'mean durations and error rates:', observations.mean(axis=0), flush=True)
    path = folder / 'observations.npz'
    save_npz(path, dict(observations=observations, groups=np.array(groups)))
    return path


def layout(phase):
    if phase == 'smoke':
        return [(cases('smoke')[0], [(2,11,11),(2,11,63),(1,11,33)]),
                ('d5_at_q4_7/X/r10', [(2,11,33)])]
    if phase == 'transfer':
        return [(group, [(CORE[config(group)[1]], 11, deadline) for deadline in (22,63)])
                for group in design('held')]
    profiles = {'pilot': [(2,11,point) for point in DEADLINES]+[(1,11,33)],
                'series': [(2,11,point) for point in DEADLINES],
                'load': [(count,11,point) for count in (1,4) for point in (11,22,33,63)],
                'cost': [(2,11,point) for point in (19,60)],
                'audit': [(2,11,point) for point in (22,63)]}
    groups = cases('pilot') if phase == 'pilot' else cases('series')
    return [(group, profiles[phase]) for group in groups]


def run(phase):
    path = calibration(True) if phase == 'smoke' else HOME / 'calibrate' / 'observations.npz'
    folder = HOME / phase
    folder.mkdir(exist_ok=True, parents=True)
    jobs = layout(phase)
    np.random.default_rng(78311).shuffle(jobs)
    methods = {'series': PRIMARY, 'pilot': PRIMARY, 'smoke': PRIMARY+[23],
               'load': [1,2,9,20,21,22], 'transfer': [1,2,9,20,22], 'cost': [1,2,9,20,22],
               'audit': [1,2,20,23]}.get(phase)
    paths = [Path(__file__), SOURCE/'feedback_policy.py', SOURCE/'feedback.cpp', SOURCE/'capacity.cpp',
             SOURCE/'ticket.h', BINARY, path]
    descriptor = dict(phase=phase, methods=methods, host=platform.processor(), jobs=jobs,
                      hashes={part.name: sha256(part.read_bytes()).hexdigest() for part in paths},
                      generator=78311, units='microseconds', source='10.5281/zenodo.13273331')
    manifest = folder/'protocol.json'
    manifest.write_text(json.dumps(descriptor, indent=2), encoding='utf8')
    rows = []
    for group, profiles in jobs:
        batch = inputs(group, phase)
        truth, index = batch[4:6]
        reference = replay(batch, [5])[0, :, 12:15]
        generator = np.random.default_rng(34229+zlib.crc32(group.encode()))
        for which in generator.permutation(len(profiles)):
            workers, period, budget = profiles[which]
            tables, estimate = compile_policy(path, budget, period, workers)
            first = generator.permutation(methods)
            order = np.r_[first, first[::-1]]
            trace = replay(batch, order, budget, period, workers, tables)
            bits = trace[:, :, 12:15]
            assert ((bits < 0) | (bits == reference)).all()
            for position, (mode, part) in enumerate(zip(order, trace)):
                rows.append(dict(group=group, first=index[0], workers=workers, period=period,
                                 budget=budget, position=position, repeat=position//len(methods),
                                 method=METHODS[mode], estimate=estimate, **summary(part, truth, budget)))
        frame = pd.DataFrame(rows)
        frame.to_csv(folder/'outcomes.csv', index=False)
        print(phase, group, len(rows), flush=True)
    print(frame.groupby(['workers','budget','method'])['failed'].sum().unstack().to_string())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','calibrate','pilot','series','load','cost','transfer','audit'])
    selection = parser.parse_args().phase
    if not __debug__:
        raise RuntimeError('Enable assertions during measurements')
    if selection == 'calibrate':
        calibration(False)
    else:
        run(selection)
