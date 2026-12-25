from experiment import np, load, sample_groups, save_npz, cached, read_cache, selection
from harmony import graph, parameters, decode, stim, zlib
from scipy import sparse
from ldpc.ckt_noise import detector_error_model_to_check_matrices
from time import perf_counter_ns
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import os


def source(group):
    raw=load(group,'detectors')
    dem=stim.DetectorErrorModel(raw['base_dem'].tobytes().decode())
    structure,extra=graph(dem,with_scores=True)
    alt=graph(stim.DetectorErrorModel(raw['second_dem'].tobytes().decode()))
    assert all(np.array_equal(structure[index],alt[index]) for index in [0,1,2,4,5])
    matrices=detector_error_model_to_check_matrices(dem)
    return raw['detection_events'],structure,extra,alt,matrices,edge_mapping(structure,matrices)


def edge_mapping(structure,matrices):
    transfer=matrices.hyperedge_to_edge_matrix.tocsc()
    transfer.sort_indices()
    single=np.flatnonzero(np.diff(transfer.indptr)==1)
    paired=np.flatnonzero(np.diff(transfer.indptr)==2)
    left=transfer.indices[transfer.indptr[paired]]
    right=transfer.indices[transfer.indptr[paired]+1]
    ids=single[np.argsort(transfer.indices[transfer.indptr[single]])]
    if not len(paired):
        return ids
    pairs=sparse.csr_matrix((np.tile(paired,2),(np.r_[left,right],np.r_[right,left])),shape=(len(ids),len(ids)))
    assert np.array_equal(pairs.indptr,structure[4])
    ordered=pairs[np.repeat(np.arange(len(ids)),np.diff(structure[4])),structure[5]].A1
    assert np.array_equal(np.sort(ordered),np.sort(np.tile(paired,2)))
    return np.r_[ids,ordered[::-1]]


def collect(group,entry,count):
    packed,*model=source(group)
    return collect_prepared(group,packed[entry],count,*model)


def collect_prepared(group,packed,count,structure,extra,alternate,matrices,mapping,alternate_member=0):
    events=np.unpackbits(packed,axis=1,bitorder='little',count=matrices.check_matrix.shape[0])
    size=len(events)
    width=min(len(structure[0]),2*int(np.max(np.sum(events,axis=1)))+40)
    buffer=np.zeros((size,width),np.int32)
    lengths=np.empty(size,np.int32)
    weights=np.log((1-matrices.priors)/matrices.priors)
    logical=matrices.observables_matrix.toarray()[0]
    predictions=[]
    durations=[]
    saved=[]
    for member in range(-1,count+1):
        index=member if member>=0 else alternate_member
        seed=zlib.crc32(group.encode())+index if index else 0
        params=parameters(alternate if member<0 else structure,seed)
        votes,times,score=decode(params,events,extra,(buffer,lengths))
        active=np.arange(width)<lengths[:,None]
        positions=mapping[buffer[active]].astype(np.int32)
        ptr=np.r_[0,np.cumsum(lengths)].astype(np.int32)
        errors=sparse.csr_matrix((np.ones(len(positions),np.uint8),positions,ptr),shape=(size,len(weights)))
        assert np.array_equal((errors@matrices.check_matrix.T).toarray()%2,events)
        assert np.array_equal((errors@logical)%2,votes)
        assert np.allclose(errors@weights,score,rtol=1e-9,atol=1e-7)
        predictions.append(votes)
        durations.append(times)
        saved.append(errors)
    stacked=sparse.vstack(saved,format='csr')
    stacked.sort_indices()
    return dict(rows=stacked.indptr,columns=stacked.indices,weights=weights,logical=logical,seconds=np.array(durations)*1e-6,
                predictions=np.array(predictions),det_offsets=matrices.check_matrix.tocsc().indptr,det_rows=matrices.check_matrix.tocsc().indices)


def make(group,stage,count):
    key=stage+'-'+str(count)+'/'+group
    path=cached('candidates',key)
    if path.exists() and stage!='smoke':
        return group+' cached'
    start=perf_counter_ns()
    entry={'smoke':slice(0,100),'pilot':slice(0,3000),'validation':slice(30000,40000),'test':slice(40000,None),
           'external':slice(40000,None),'full':slice(None)}[stage]
    records=collect(group,entry,count)
    save_npz(path,records)
    return group+' '+str(records['predictions'].shape)+' '+str(round((perf_counter_ns()-start)*1e-9,2))


def cases(stage):
    if stage=='external':
        return sample_groups('unseen')+sample_groups('duration')
    return sample_groups('smoke' if stage in ('smoke','pilot') else 'all' if stage=='full' else 'familiar')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',default='smoke',choices=['smoke','pilot','validation','test','external','full'])
    parser.add_argument('--count',type=int,default=15)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    groups=cases(args.stage)
    with ProcessPoolExecutor(min(len(groups),args.workers,max(1,os.cpu_count()//2))) as pool:
        jobs=[pool.submit(make,group,args.stage,args.count) for group in groups]
        for index,job in enumerate(as_completed(jobs),1):
            print(index,job.result(),flush=True)
