from argparse import ArgumentParser
import ctypes
import json
import math
from pathlib import Path

import numpy as np

from feedback_stats import HOME
from series_run import cases, location, prepare


LIBRARY = ctypes.CDLL(str(Path(__file__).resolve().parent / 'vendor' / 'feedback_walk.dll'))
LIBRARY.audit.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]
LIBRARY.walk.argtypes = [ctypes.c_int]*5 + [ctypes.c_double]*3 + [ctypes.c_void_p]*4


def exact(matrix):
    def partitions(nodes, signed, absolute):
        if not nodes:
            yield signed, absolute
            return
        head, *rest = nodes
        even, odd = matrix[head, -2:]
        yield from partitions(rest, signed*(even-odd), absolute*(even+odd))
        for pos, partner in enumerate(rest):
            weight = matrix[head, partner]
            yield from partitions(rest[:pos]+rest[pos+1:], signed*weight, absolute*weight)
    signed, absolute = zip(*partitions(range(len(matrix)), 1., 1.))
    return math.fsum(signed), math.fsum(absolute)


def check(matrix, limit, threshold):
    answer = np.empty(4+len(matrix))
    assert matrix.flags.c_contiguous
    assert LIBRARY.audit(len(matrix), limit, threshold, matrix.ctypes.data, answer.ctypes.data) == 0
    center, radius, contrast, definite = answer[:4]
    signed, absolute = exact(matrix)
    scaled = signed*math.prod(answer[4:])
    assert abs(scaled) <= 1+1e-12
    assert abs(scaled-center) <= radius+1e-12
    if definite:
        assert (signed < 0) == (center < 0)
    if not threshold and limit >= 2**len(matrix):
        assert radius == 0
        assert math.isclose(contrast, abs(signed)/absolute, abs_tol=1e-12)
    return int(definite)


def audit_random(random, count):
    resolved = 0
    for index in range(count):
        size = index % 10
        matrix = np.exp(random.uniform(-30., 0., (size, size+2)))
        if size and index % 4 == 0:
            matrix[0,-2] = matrix[0,-1]
        check(matrix, 1 << size, 0.)
        resolved += check(matrix, int(random.integers(1, 60)), random.choice([0., .03, .3, .5]))
    return resolved


def audit_graph(group, count):
    with np.load(location(group)) as data:
        size, arrays, owners = prepare(data)
        raw = data['detection_events'][:1500]
    left, right, logical, weight = owners[-1][:4]
    primary = arrays[5] == 0
    internal = primary & (right >= 0)
    exits = primary & (right < 0)
    adjacency = np.zeros((size[0], size[0]))
    boundary = np.zeros((size[0], 2))
    adjacency[left[internal], right[internal]] = np.exp(-weight[internal]*1.e-5)
    boundary[left[exits], logical[exits]] = np.exp(-weight[exits]*1.e-5)
    kernel = np.linalg.inv(np.eye(size[0])-adjacency-adjacency.T)
    targets = kernel @ boundary
    active = np.unpackbits(raw, axis=1, bitorder='little', count=size[0]).astype(bool)
    active[:, np.unique(left[~primary])] = False
    active[:, np.unique(right[~primary & (right >= 0)])] = False
    sample = np.flatnonzero(active.sum(axis=1) <= 8)[:count]
    assert len(sample) == count
    records = np.ascontiguousarray(raw[sample])
    output = np.empty((count, 8))
    assert LIBRARY.walk(*size[:2], count, raw.shape[1], 1024, 1., .85, 0., arrays[5].ctypes.data,
                        arrays[-1][8:].ctypes.data, records.ctypes.data, output.ctypes.data) == 0
    for index, row in zip(sample, output):
        subset = active[index]
        matrix = np.column_stack([kernel[subset][:,subset], targets[subset]])
        signed, _ = exact(matrix)
        assert (row[0] < 0) == (signed < 0)
        check(matrix, 64, .5)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'verify'])
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    small = options.phase == 'smoke'
    count = 30 if small else 2000
    samples = 5 if small else 250
    definite = audit_random(np.random.default_rng(8773), count)
    groups = cases('smoke' if small else 'pilot')
    for group in groups:
        audit_graph(group, samples)
    result = dict(random=count, resolved=definite, graphs=len(groups), records=samples*len(groups))
    print(result)
    directory = HOME / 'walk_check'
    directory.mkdir(exist_ok=True, parents=True)
    (directory/(options.phase+'.json')).write_text(json.dumps(result, indent=2), encoding='utf8')
