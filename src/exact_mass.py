from experiment import np, read_cache
import ctypes
from pathlib import Path


KERNEL=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'trellis.dll')).partition_region
KERNEL.argtypes=[ctypes.c_int]*7+[ctypes.c_int64]+[ctypes.c_void_p]*9


def compare(bundle,count,mode=1,alternate=True,limit=1<<16,maximize=False,decision_only=False,support_only=False,incremental=False):
    total,size=bundle['predictions'].shape
    assert count+2<=total and count>=0 and 0<=mode<1000
    result=np.empty(size,np.float64)
    report=np.empty((size,6),np.int64)
    duration=np.empty(size,np.float64)
    arrays=[np.ascontiguousarray(bundle[key],dtype=np.int32) for key in ['rows','columns','det_offsets','det_rows']]
    arrays.extend([np.ascontiguousarray(bundle['logical'],np.uint8),np.ascontiguousarray(bundle['weights'],np.float64)])
    assert np.all(arrays[3]>=0) and np.all(np.diff(arrays[2])>=1)
    assert not (decision_only and maximize)
    assert not support_only or mode>=3
    encoded=mode+1000*int(decision_only)
    kernel=KERNEL
    if incremental:
        kernel=ctypes.CDLL(str(Path(__file__).parent/'vendor'/'incremental.dll')).partition_region
        kernel.argtypes=KERNEL.argtypes
        encoded+=2000
    status=kernel(size,int(arrays[3].max())+1,len(arrays[5]),int(not alternate),count+2,-encoded-1 if maximize else encoded,int(support_only),limit,
                  *[value.ctypes.data for value in arrays+[result,report,duration]])
    assert status==0
    if decision_only:
        result=np.sign(result)
    return result,report,duration


def brute(bundle,count,mode,shot,max_bits=14,alternate=True):
    size=bundle['predictions'].shape[1]
    ptr,cols,offsets,rows=[bundle[key] for key in ('rows','columns','det_offsets','det_rows')]
    candidates=[set(cols[ptr[pos]:ptr[pos+1]]) for pos in range(shot+size*int(not alternate),size*(count+2),size)]
    base=candidates[int(alternate)]
    intersection=set.intersection(*candidates)
    region=set.union(*candidates)
    if mode<3:
        region-=intersection
    def detectors(edge):
        return set(rows[offsets[edge]:offsets[edge+1]])
    if mode and region:
        active=set.union(*[detectors(edge) for edge in region])
        region={edge for edge in range(len(offsets)-1) if detectors(edge)<=active}
        if mode==1:
            region-=intersection
    if len(region)>max_bits or not region:
        return None
    edges=list(region)
    trial=(np.arange(1<<len(edges))[:,None]>>np.arange(len(edges)))&1
    incidence=np.zeros((len(edges),int(max(rows))+1),np.uint8)
    for index,edge in enumerate(edges):
        incidence[index,list(detectors(edge))]=1
    columns=incidence[:,incidence.any(axis=0)]
    cycles=trial[~np.any((trial@columns)%2,axis=1)]
    parity=cycles@bundle['logical'][edges]%2
    if not parity.any():
        return np.inf
    errors=cycles^np.isin(edges,list(base)).astype(int)
    energies=errors@bundle['weights'][edges]
    return np.logaddexp.reduce(-energies[parity==0])-np.logaddexp.reduce(-energies[parity==1])


def check():
    from candidates import cases
    for group in cases('smoke'):
        bundle=read_cache('candidates','smoke-15/'+group)
        tested=0
        both=0
        for mode in range(4):
            for count in (0,3,15):
                ratios,stats,duration=compare(bundle,count,mode)
                disagree=(bundle['predictions'][:count+2]!=bundle['predictions'][1]).any(axis=0)
                assert not np.any(np.isposinf(ratios)&disagree)
                for shot in np.flatnonzero((stats[:,0]>0)&(stats[:,0]<=14))[:12]:
                    expected=brute(bundle,count,mode,shot)
                    assert expected is not None and np.isclose(ratios[shot],expected,atol=1e-8)
                    tested+=1
                    both+=int(np.isfinite(expected))
        print(group,'checked',tested,'two classes',both)


if __name__=='__main__':
    check()
