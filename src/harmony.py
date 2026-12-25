from experiment import sample_groups, config, load, cached, save_npz, np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
import argparse
import ctypes
import zlib
import stim
from ldpc.ckt_noise import detector_error_model_to_check_matrices


ENGINE=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'passes.dll')).run_passes
ENGINE.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*18+[ctypes.c_int]


def graph(dem,total=False,with_scores=False):
    matrices=detector_error_model_to_check_matrices(dem)
    return graph_matrices(matrices,total,with_scores)


def graph_matrices(matrices,total=False,with_scores=False):
    edges=matrices.edge_check_matrix.tocsc()
    edges.sort_indices()
    transfer=matrices.hyperedge_to_edge_matrix.tocsc()
    assert np.all(np.isin(np.diff(transfer.indptr),[1,2]))
    assert (edges@transfer!=matrices.check_matrix).nnz==0
    assert np.array_equal((matrices.edge_observables_matrix@transfer).toarray()%2,matrices.observables_matrix.toarray())
    left=edges.indices[edges.indptr[:-1]]
    right=np.where(np.diff(edges.indptr)==2,edges.indices[edges.indptr[1:]-1],-1)
    observables=matrices.edge_observables_matrix.toarray()[0]
    joint=(transfer.multiply(matrices.priors)@transfer.T).tocsr()
    marginal=joint.diagonal()
    joint.setdiag(0)
    joint.eliminate_zeros()
    pairs=joint.tocoo()
    prior=marginal if total else transfer@(matrices.priors*(np.diff(transfer.indptr)==1))
    assert prior.min()>0 and np.max(prior)<0.5
    conditional=pairs.data/marginal[pairs.row]
    structure=(left,right,observables,prior,joint.indptr,joint.indices,conditional)
    if with_scores:
        from scipy.sparse.csgraph import connected_components
        assert joint.nnz==2*np.count_nonzero(np.diff(transfer.indptr)==2)
        count,labels=connected_components(edges@edges.T)
        colors=labels[left].astype(np.int32)
        assert count in (1,2) and np.all(colors[pairs.row]!=colors[pairs.col])
        single=np.log((1-prior)/prior)
        gain=single[pairs.row]+single[pairs.col]-np.log((1-pairs.data)/pairs.data)
        return structure,(colors,single,gain)
    return structure


def parameters(structure,seed):
    left,right,observables,prior,offsets,linked,conditional=structure
    rng=np.random.default_rng(seed)
    def perturb(probability,scale):
        changed=probability if seed==0 else probability*rng.uniform(1-scale,1+scale,len(probability))
        return 2*np.rint(-np.log(np.clip(changed,1e-14,1))*50000)
    return [np.ascontiguousarray(item,np.int32) for item in (left,right,observables,perturb(prior,1),
            perturb(prior,0.8),offsets,linked,perturb(conditional,0.5))]


def decode(params,events,score_args=None,trace=None):
    left=params[0]
    counts=np.count_nonzero(events,axis=1)
    offsets=np.r_[0,counts.cumsum()].astype(np.int32)
    indices=events.nonzero()[1].astype(np.int32)
    answer=np.zeros(len(events),np.uint8)
    times=np.zeros(len(events),np.float32)
    scores=np.empty(len(events),np.float64)
    extra=[None]*4 if score_args is None else [item.ctypes.data for item in (*score_args,scores)]
    traced=[None,None,0] if trace is None else [trace[0].ctypes.data,trace[1].ctypes.data,trace[0].shape[1]]
    status=ENGINE(events.shape[1],len(left),len(events),*[item.ctypes.data for item in (*params,offsets,indices,answer,times)],*extra,*traced)
    assert status==0 and answer.max()<=1 and times.min()>=0
    return (answer,times) if score_args is None else (answer,times,scores)


def reference(params,events):
    from pymatching import Matching
    left,right,obs,first,second,offsets,linked,changed=params
    def solve(weights):
        engine=Matching()
        for index,(src,dst) in enumerate(zip(left,right)):
            if dst<0:
                engine.add_boundary_edge(src,weight=weights[index]/100000,fault_ids=0 if obs[index] else None)
            else:
                engine.add_edge(src,dst,weight=weights[index]/100000,fault_ids=0 if obs[index] else None)
        return engine
    ids={(int(src),int(dst)):index for index,(src,dst) in enumerate(zip(left,right))}
    plain=solve(first)
    for row in events:
        updated=second.copy()
        for src,dst in plain.decode_to_edges_array(row):
            edge=ids[(src,dst) if dst==-1 or src<dst else (dst,src)]
            affected=slice(offsets[edge],offsets[edge+1])
            np.minimum.at(updated,linked[affected],changed[affected])
        yield int(solve(updated).decode(row)[0])


def chunk(group,start,stop,smoke):
    folder='smoke/harmony' if smoke else 'harmony'
    path=cached(folder,group+'-'+str(start))
    if path.exists() and not smoke:
        return group+' cached'
    record=load(group,'detectors')
    dem=stim.DetectorErrorModel(record['base_dem'].tobytes().decode())
    events=np.unpackbits(record['detection_events'][:600 if smoke else None],axis=1,bitorder='little')
    structure=graph(dem)
    answers=[]
    elapsed=[]
    for index in range(start,stop):
        params=parameters(structure,zlib.crc32(group.encode())+index if index else 0)
        pred,cost=decode(params,events)
        if smoke and index==1:
            small=events[:10]
            assert np.array_equal(list(reference(params,small)),pred[:len(small)])
            assert np.array_equal(decode(params,events[::-1].copy())[0],pred[::-1])
        answers.append(pred)
        elapsed.append(cost)
    output={'votes':np.array(answers),'us':np.array(elapsed)}
    save_npz(path,output)
    info=[round(float(np.mean(output['us'])),2)]
    if smoke:
        truth=load(group)['truth'][:len(events)]
        info.extend([int(sum(answers[0]!=truth)),int(sum((np.mean(answers[1:],axis=0)>0.5)!=truth))])
    return group+' '+str(start)+' '+str(info)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('smoke','all'),default='smoke')
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    small=args.stage=='smoke'
    cases=sample_groups(args.stage)
    with ProcessPoolExecutor(min(len(cases),args.workers,max(1,os.cpu_count()//2))) as pool:
        jobs=[pool.submit(chunk,group,start,8 if small else start+4,small) for group in cases for start in ([0] if small else range(0,52,4))]
        for index,job in enumerate(as_completed(jobs),1):
            msg=job.result()
            if small or index%40==0 or index==len(jobs):
                print(index,msg,flush=True)
