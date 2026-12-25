import ctypes
import os
import shutil
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def adjacency(matrix):
    rows=matrix.tocsr()
    rows.sort_indices()
    counts=np.diff(rows.indptr)
    table=np.zeros((rows.shape[0],max(counts)),np.int32)
    table[np.arange(table.shape[1])<counts[:,None]]=rows.indices+1
    return table


def encode(matrices):
    check=matrices.edge_check_matrix.tocsc()
    transfer=matrices.hyperedge_to_edge_matrix.tocsc()
    logical=matrices.edge_observables_matrix.toarray()[0]
    count,parts=connected_components(check@check.T)
    assert count==2
    colors=parts[check.indices[check.indptr[:-1]]]
    active=np.unique(colors[logical==1])
    assert len(active)==1
    det_order=np.argsort(parts==active[0],kind='stable')
    edge_order=np.argsort(colors==active[0],kind='stable')
    mx=np.count_nonzero(parts!=active[0])
    nx=np.count_nonzero(colors!=active[0])
    nz=len(edge_order)-nx
    pairs=np.diff(transfer.indptr)==2
    single=np.flatnonzero(~pairs)
    assert len(single)==len(edge_order)
    identity=single[np.argsort(transfer.indices[transfer.indptr[single]])[edge_order]]
    columns=np.r_[identity,np.flatnonzero(pairs)]
    projected=transfer[edge_order,:][:,columns]
    assert np.all(projected[:nx,nx+nz:].sum(axis=0).A1==1) and np.all(projected[nx:,nx+nz:].sum(axis=0).A1==1)
    base=check[det_order,:][:,edge_order]
    assert (base@projected!=matrices.check_matrix[det_order,:][:,columns]).nnz==0
    big=sparse.bmat([[base,None],[sparse.eye(nx+nz),projected]],format='csr')
    priors=matrices.priors[columns]
    initial=projected@priors
    llr=np.r_[np.zeros(nx+nz),np.log((1-priors)/priors)]
    return (adjacency(big),adjacency(big.T),det_order,nx,nz,mx,base[mx:,nx:].toarray().astype(np.int8,order='C'),
            logical[edge_order[nx:]].copy().astype(np.int8),llr,np.log((1-initial)/initial))


class Gari:
    def __init__(self,matrices,ensemble=1):
        with os.add_dll_directory(str(Path(shutil.which('gcc')).parent)):
            engine=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'hbp.dll'))
        self.func=engine.ldpc_dec_msaa_quantum_serial_big_matrix_c_ensemble_batched_ler
        self.func.restype=None
        self.args=encode(matrices)
        self.ensemble=ensemble

    def __call__(self,syndrome):
        rows,cols,order,nx,nz,mx,dz,logical,llr,weights=self.args
        signal=np.ones(len(rows),np.int8)
        signal[:len(order)]-=2*syndrome[order].astype(np.int8)
        answer=np.full(1,-1,np.int8)
        used=np.full(1,-1,np.int32)
        args=[llr,weights,1,len(llr),400,rows,*rows.shape,cols,*cols.shape,ctypes.c_double(0.96875),signal,
              1,len(order),mx,2,1,1,self.ensemble,ctypes.c_char(b'i'),nx,nz,mx,len(order),dz,*dz.shape,logical,1,nz,answer,used]
        self.func(*[ctypes.c_void_p(value.ctypes.data) if isinstance(value,np.ndarray) else int(value) if isinstance(value,np.integer) else value for value in args])
        assert 0<=used[0]<=400 and answer[0] in (0,1)
        return int(answer[0]),used[0]<400
