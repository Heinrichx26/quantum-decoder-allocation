from experiment import np
from candidates import edge_mapping
from harmony import graph_matrices, detector_error_model_to_check_matrices
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components
from types import SimpleNamespace


def physical(model):
    rates={}
    parity={}
    for item in model.flattened():
        if item.type!='error':
            continue
        touched=set()
        flip=0
        for target in item.targets_copy():
            if target.is_relative_detector_id():
                touched.symmetric_difference_update((target.val,))
            if target.is_logical_observable_id():
                assert target.val==0
                flip^=1
        key=tuple(sorted(touched))
        if not key:
            assert not flip
            continue
        assert parity.setdefault(key,flip)==flip
        old=rates.get(key,0.)
        rates[key]=old+(1-2*old)*item.args_copy()[0]
    return rates,parity


def incidence(keys,size):
    offsets=np.cumsum([0]+[len(key) for key in keys],dtype=np.int32)
    rows=np.fromiter((index for key in keys for index in key),np.int32)
    return csc_matrix((np.ones(len(rows),np.uint8),rows,offsets),shape=(size,len(keys)))


def geometry(circuit):
    decomposition=detector_error_model_to_check_matrices(circuit)
    graph=decomposition.edge_check_matrix.tocsc()
    parts,colors=connected_components(graph@graph.T)
    assert 1<=parts<=2
    rates,logical=physical(circuit)
    def decompose(key):
        return tuple(sorted({tuple(vertex for vertex in key if colors[vertex]==colors[index]) for index in key}))
    segments={key:decompose(key) for key in rates}
    edges=sorted(set(piece for pieces in segments.values() for piece in pieces))
    for key,pieces in segments.items():
        assert all(1<=len(piece)<=2 and piece in logical for piece in pieces)
        assert sum(logical[piece] for piece in pieces)%2==logical[key]
    return colors,logical,segments,edges,rates


def prepare(geometry_data,calibration=None):
    colors,logical,segments,edges,rates=geometry_data
    if calibration is not None:
        rates,parity=physical(calibration)
        assert all(logical[key]==flip for key,flip in parity.items())
    numbering={key:index for index,key in enumerate(edges)}
    keys=edges+sorted(key for key in rates if key not in numbering and rates[key]>0)
    pairs=[tuple(sorted(numbering[piece] for piece in segments[key])) for key in keys]
    priors=np.array([max(1e-15,rates.get(key,0.)) for key in keys])
    assert priors.max()<0.5
    checked=incidence(keys,len(colors))
    obs=csc_matrix(np.array([[logical[key] for key in keys]],np.uint8))
    matrices=SimpleNamespace(check_matrix=checked,observables_matrix=obs,priors=priors,
        edge_check_matrix=checked[:,:len(edges)],edge_observables_matrix=obs[:,:len(edges)],
        hyperedge_to_edge_matrix=incidence(pairs,len(edges)))
    structure,extra=graph_matrices(matrices,with_scores=True)
    return structure,extra,structure,matrices,edge_mapping(structure,matrices)
