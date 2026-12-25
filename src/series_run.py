from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import platform
import ctypes
import json
import sys
import zlib
from experiment import RESULTS, np, save_npz, cached
from harmony import graph, parameters, stim, detector_error_model_to_check_matrices, decode
from candidates import edge_mapping
from series_data import cases, location
from ticket_run import START, PERIOD, LIMITS, METHODS


SOURCE=Path(__file__).parent
BINARY=SOURCE/'vendor'/'capacity.dll'
DISPATCH=ctypes.CDLL(str(BINARY)).capacity
DISPATCH.argtypes=START.argtypes
NAMES=(*METHODS,'disagreement','last','reuse','reserve','unconditional_reuse')


def prepare(record):
    model=stim.DetectorErrorModel(record['base_dem'].tobytes().decode())
    main,extra=graph(model,with_scores=True)
    alt=graph(stim.DetectorErrorModel(record['second_dem'].tobytes().decode()))
    assert all(np.array_equal(main[index],alt[index]) for index in (0,1,2,4,5))
    matrices=detector_error_model_to_check_matrices(model)
    mapping=edge_mapping(main,matrices)
    edges=len(main[0])
    conversion=np.r_[mapping[:edges],mapping[edges:][::-1]].astype(np.int32)
    owners=[parameters(alt,0),parameters(main,0)]
    addresses=np.array([part.ctypes.data for owner in owners for part in owner],np.uintp)
    matrix=matrices.check_matrix.tocsc()
    logical=np.ascontiguousarray(matrices.observables_matrix.toarray()[0],np.uint8)
    weights=np.log((1-matrices.priors)/matrices.priors)
    arrays=[matrix.indptr,matrix.indices,logical,weights,conversion,*extra,addresses]
    assert all(item.flags.c_contiguous for item in arrays)
    assert [item.dtype for item in arrays]==[np.int32,np.int32,np.uint8,np.float64,np.int32,np.int32,np.float64,np.float64,np.uintp]
    assert matrix.has_sorted_indices and np.all((main[2]==0)|((main[1]<0)&(extra[0]==0)))
    assert np.array_equal(logical[mapping[:edges]],main[2])
    return (matrix.shape[0],edges,matrix.shape[1]),arrays,owners


def order_for(group,workers,stage):
    methods=[0,1,2,4,5,9,10,11,12,13] if workers==2 else [1,2,5,9,11,12,13]
    if stage=='smoke':
        methods=list(range(len(NAMES)))
    rng=np.random.default_rng(833402+zlib.crc32(group.encode())+workers)
    first=rng.permutation(methods)
    return np.ascontiguousarray(np.r_[first,first[::-1]],np.int32)


def validate(trace,order,workers):
    bits=trace[:,:,12:15]
    issued=trace[:,:,5:8]
    receipt=trace[:,:,9:12]
    state=trace[:,:,4]
    assert np.isin(bits,[-1,0,1]).all() and np.isin(state,range(6)).all()
    assert np.all((bits>=0)==(issued>=0)) and np.all((bits>=0)==(receipt>=0))
    assert (receipt>=issued).all() and (trace[:,:,0]>=0).all()
    assert np.all((issued<0)|(issued>=trace[:,:,0,None]))
    assert (issued.max(axis=2)<=trace[:,:,1]).all() and (issued.max(axis=2)>=0).all()
    assert np.all((trace[:,:,2]>=0)&(trace[:,:,2]<workers))
    assert np.array_equal(order,order[::-1])
    base=bits[order==5][0]
    reduced=bits[order==13][0]
    assert (base>=0).all() and (reduced>=0).all() and np.array_equal(base[:,:2],reduced[:,:2])
    for index,(mode,part) in enumerate(zip(order,trace)):
        for slot in range(workers):
            jobs=np.flatnonzero(part[:,2]==slot)
            assert np.all(np.diff(jobs)*PERIOD+part[jobs[1:],0]+1e-5>=part[jobs[:-1],1])
        if mode in (0,6):
            continue
        levels=bits[index]
        if mode==10:
            assert ((levels>=0).sum(axis=1)==1).all()
        else:
            assert (levels[:,0]>=0).all()
            assert np.array_equal(levels[:,1]<0,state[index]==5)
            refined=state[index]==0 if mode in (4,7) else np.isin(state[index],[2,3,4])
            assert np.array_equal(levels[:,2]>=0,refined),mode
            for depth in [1,2]:
                assert ((receipt[index,:,depth]<0)|(receipt[index,:,depth]>=receipt[index,:,depth-1])).all()
        reference=reduced if mode in (11,12,13) else base
        depth=2 if mode in (3,4,7) else 3
        assert ((levels[:,:depth]<0)|(levels[:,:depth]==reference[:,:depth])).all()
        if mode==9:
            assert ((levels[:,2]<0)|(levels[:,0]!=levels[:,1])).all()
        if mode in (5,13):
            assert (levels[:,2]>=0).all()
        accepted=np.isin(state[index],[2,3])
        assert np.array_equal(base[accepted,1],levels[accepted,2])
    assert (bits[order==5]==base).all() and (bits[order==13]==reduced).all()


def execute(group,workers,stage):
    target=cached('capacity/'+stage+'/workers'+str(workers),group)
    if target.exists() and stage=='series':
        with np.load(target) as prior:
            assert np.array_equal(prior['order'],order_for(group,workers,stage))
            assert prior['binary']==sha256(BINARY.read_bytes()).hexdigest()
        return
    count={'smoke':2000,'pilot':10000,'series':50000 if workers==2 else 10000}[stage]
    shots=np.arange(50000-count,50000)
    order=order_for(group,workers,stage)
    with np.load(location(group)) as record:
        size,arrays,owners=prepare(record)
        packed=record['detection_events']
        truth=record['truth'][shots]
        controls={key:record[key][shots] for key in ('base','harmony','second','si_harmony')}
    with np.load(location('sample_00/'+group.split('/',1)[1])) as warm:
        raw=np.ascontiguousarray(np.vstack([warm['detection_events'][:64],packed[shots]]))
    trace=np.full((len(order),count,16),-1.,np.float64)
    status=DISPATCH(*size,count,raw.shape[1],workers,len(order),PERIOD,
                    *[item.ctypes.data for item in [*arrays,raw,order,trace]])
    if status:
        raise RuntimeError((group,status))
    validate(trace,order,workers)
    if 0 in order:
        reference=decode(owners[1],np.unpackbits(raw[64:],axis=1,bitorder='little',count=size[0]))[0]
        assert (trace[order==0,:,13]==reference).all()
    keep=np.concatenate([trace[:,:,:5],trace[:,:,9:15]],axis=2)
    save_npz(target,dict(trace=keep,truth=truth,shots=shots,order=order,period=PERIOD,**controls,
            binary=sha256(BINARY.read_bytes()).hexdigest()))
    print(group,workers,'verified',count,flush=True)


def main(stage):
    home=RESULTS/'capacity'/stage
    home.mkdir(exist_ok=True,parents=True)
    jobs=[(group,workers) for group in cases(stage) for workers in (1,2)]
    np.random.default_rng(93769).shuffle(jobs)
    paths=[*SOURCE.glob('*.h'),SOURCE/'windows.cpp',SOURCE/'capacity.cpp',SOURCE/'series_data.py',SOURCE/'archive72.py',
           SOURCE/'harmony.py',SOURCE/'candidates.py',SOURCE/'ticket_run.py',Path(__file__),BINARY,
           *[location(group) for group in cases(stage)+cases('smoke')]]
    hashes={item.relative_to(RESULTS.parent).as_posix():sha256(item.read_bytes()).hexdigest() for item in paths}
    protocol=dict(jobs=jobs,platform=platform.platform(),processor=platform.processor(),python=sys.version,hashes=hashes,
        policy={'1':'prefix','2':'region'},primary_workers=2,reference_us=63,band_us=[46,80],
        primary_contrasts=['prefix','last','disagreement','always','two_priors','native'],
        resampling_unit='acquisition with both bases and both repeat orders',
        alternative_cost='wrong + miss / 2',source='10.5281/zenodo.13273331',
        period=PERIOD,limits=LIMITS,names=NAMES,columns='wait finish worker overflow status first_time corr_time update_time first_bit corr_bit update_bit'.split())
    manifest=home/'protocol.json'
    if manifest.exists() and stage=='series':
        assert json.loads(manifest.read_text(encoding='utf8'))==json.loads(json.dumps(protocol))
    else:
        manifest.write_text(json.dumps(protocol,indent=2),encoding='utf8')
    for group,workers in jobs:
        execute(group,workers,stage)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    main(parser.parse_args().stage)
