from experiment import np, RESULTS, config, sample_groups, cached, save_npz, load, read_cache, split
from candidates import source
from harmony import parameters,zlib
from pathlib import Path
from time import perf_counter
from argparse import ArgumentParser
import ctypes
import platform
import json


LIB=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'service.dll'))
PROFILE=LIB.profile_stream
PROFILE.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*11
WARM=50
CALIBRATE=500
TEST=3000


def prepare(group,members=15):
    packed,main,extra,alternate,matrices,mapping=source(group)
    order=[parameters(alternate,0),parameters(main,0)]
    order.extend(parameters(main,zlib.crc32(group.encode())+index) for index in range(1,members+1))
    table=np.array([item.ctypes.data for choices in order for item in choices],np.uintp)
    check=matrices.check_matrix.tocsc()
    assert check.has_sorted_indices and extra[0].dtype==np.int32
    weights=np.log((1-matrices.priors)/matrices.priors)
    logical=np.ascontiguousarray(matrices.observables_matrix.toarray()[0],np.uint8)
    edge_count=len(main[0])
    conversion=np.concatenate([mapping[:edge_count],mapping[edge_count:][::-1]]).astype(np.int32)
    arrays=[check.indptr,check.indices,logical,weights,conversion,*extra,table]
    assert [item.dtype for item in arrays]==[np.int32,np.int32,np.uint8,np.float64,np.int32,np.int32,np.float64,np.float64,np.uintp]
    assert all(item.flags.c_contiguous for item in arrays)
    size=(check.shape[0],len(main[0]),check.shape[1])
    return packed,size,arrays,order


def verify(group,index,trace):
    with np.load(cached('evidence',group)) as evidence:
        assert np.array_equal(trace[:,10],evidence['base'][index])
        assert np.array_equal(trace[:,11],evidence['base'][index])
        assert np.array_equal(trace[:,15],evidence['other'][index])
        assert np.array_equal(trace[:,17],evidence['oppose'][index,:3].sum(axis=1))
        assert np.array_equal(trace[:,19],evidence['oppose'][index,3:15].sum(axis=1))
    with np.load(cached('refine',group)) as mass,np.load(cached('contraction/held',group)) as saved:
        for name,column in [('seed',14),('alt_only',16)]:
            assert np.array_equal(trace[:,column].astype(np.float32),mass[name][index],equal_nan=True)
        local=np.searchsorted(saved['indices'],index)
        assert np.array_equal(saved['indices'][local],index)
        for key,backup,column in [('joint','narrow',18),('deep','wide',20)]:
            odds=saved[key][local]
            target=np.where(np.isnan(odds),mass[backup][index],odds)
            assert np.array_equal(trace[:,column].astype(np.float32),target,equal_nan=True)
        assert np.array_equal(trace[:,21].astype(np.float32),mass['wide'][index],equal_nan=True)
    assert np.isfinite(trace[:,:10]).all() and np.all(trace[:,:10]>=0)


def run(group,small):
    packed,size,arrays,order=prepare(group)
    count=100 if small else TEST
    train=50 if small else CALIBRATE
    begin=40000 if split(group)=='familiar' else 0
    shots=np.r_[np.arange(begin,begin+WARM+train),np.arange(50000-count,50000)]
    raw=np.ascontiguousarray(packed[shots])
    output=np.full((len(raw),22),np.nan)
    start=perf_counter()
    result=PROFILE(*size,len(raw),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,output]])
    total=perf_counter()-start
    assert not result
    verify(group,shots,output)
    truth=load(group)['truth'][shots]
    folder='service/'+('smoke' if small else 'held')
    save_npz(cached(folder,group),dict(shot=shots[WARM:],trace=output[WARM:],truth=truth[WARM:],calibration=train,wall_seconds=total))
    print(group,round(total,2),np.rint(output[-count:,:10].mean(axis=0)).astype(int).tolist(),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    args=parser.parse_args()
    small=args.stage=='smoke'
    groups=sample_groups('smoke' if small else 'all')
    np.random.default_rng(3178).shuffle(groups)
    for group in groups:
        run(group,small)
    record=dict(cpu=platform.processor(),platform=platform.platform(),warm=WARM,calibration=50 if small else CALIBRATE,
        test=100 if small else TEST,order=groups,units='microseconds',threads=1,
        columns='fast primary seed alternate pair extra3 sum5 extra12 sum17 union17 fast_bit primary_bit detectors nll seed_odds flip_alt pair_odds flips3 five_odds flips12 full_odds union_odds'.split())
    (RESULTS/'service'/args.stage/'protocol.json').write_text(json.dumps(record,indent=2),encoding='utf8')
