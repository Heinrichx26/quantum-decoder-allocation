from experiment import np, RESULTS
from exact_mass import compare
from scipy.sparse import csr_matrix
import json


def bundle_for(matrix,logical,weights,picks):
    rows=csr_matrix(picks)
    det=csr_matrix(matrix.T)
    return dict(rows=rows.indptr,columns=rows.indices,logical=logical,weights=weights,
                predictions=((picks@logical)%2)[:,None],det_offsets=det.indptr,det_rows=det.indices)


def exact(events,logical,weights,base):
    selected=(events@logical%2)!=(base@logical%2)
    if not selected.any():
        return np.inf
    logp=-(events@weights)
    return np.logaddexp.reduce(logp[~selected])-np.logaddexp.reduce(logp[selected])


def width(cycles):
    columns=cycles.shape[1]
    start=np.where(cycles.any(axis=1),cycles.argmax(axis=1),columns)
    end=np.where(cycles.any(axis=1),columns-1-cycles[:,::-1].argmax(axis=1),-1)
    return np.array([len(cycles)//(np.sum(end<pos)*np.sum(start>pos)) for pos in range(columns)])


def witness():
    matrix=np.array([[1,0,1,1],[0,1,1,1]],dtype=int)
    logical=np.array([1,0,0,1])
    weights=-np.log([.30,.30,.10,.04])
    picks=np.tile([0,0,1,0],(5,1))
    configurations=np.array([[0,0,1,0],[0,0,0,1],[1,1,0,0],[1,1,1,1]])
    assert np.all((configurations@matrix.T)%2==1)
    wanted=exact(configurations,logical,weights,picks[1])
    example=bundle_for(matrix,logical,weights,picks)
    ratio=compare(example,3,3)[0][0]
    assert np.isposinf(compare(example,3,3,support_only=True)[0][0])
    assert np.isclose(ratio,wanted) and ratio<0
    return dict(leading=.1,even=.10036,odd=.13,log_ratio=float(ratio))


def trial(rng):
    total=int(rng.integers(4,13))
    matrix=rng.integers(0,2,(int(rng.integers(2,6)),total))
    matrix[0,~matrix.any(axis=0)]=1
    order=np.argsort(matrix.shape[0]-1-matrix[::-1].argmax(axis=0),kind='stable')
    matrix=matrix[:,order]
    logical=rng.integers(0,2,total)
    weights=rng.uniform(.1,7.,total)
    possible=(np.arange(1<<total)[:,None]>>np.arange(total))&1
    cycles=possible[(possible@matrix.T%2==0).all(axis=1)]
    counts=width(cycles)
    cuts=0
    for pos in np.flatnonzero(cycles.any(axis=0)):
        active=cycles[cycles[:,pos]>0]
        first=active.argmax(axis=1).max()
        last=total-1-active[:,::-1].argmax(axis=1).max()
        saved=(counts[first:last+1].sum()+counts[pos])//2
        after=np.delete(cycles[cycles[:,pos]==0],pos,axis=1)
        assert saved==counts.sum()-width(after).sum()
        cuts+=1
    base=rng.integers(0,2,total)
    picks=cycles[rng.integers(0,len(cycles),5)]^base
    bundle=bundle_for(matrix,logical,weights,picks)
    support=picks.any(axis=0)
    restricted=cycles[~cycles[:,~support].any(axis=1)]^picks[1]
    union=compare(bundle,3,3,support_only=True)[0][0]
    assert np.isclose(exact(restricted,logical,weights,picks[1]),union,atol=1e-10)
    inside=(matrix@picks.any(axis=0).astype(int))>0
    keep=~matrix[~inside].any(axis=0)
    possibilities=cycles[~cycles[:,~keep].any(axis=1)]^picks[1]
    expected=exact(possibilities,logical,weights,picks[1])
    signs=(possibilities@logical%2)!=(picks[1]@logical%2)
    target=(possibilities[signs]@weights).min()-(possibilities[~signs]@weights).min() if signs.any() else np.inf
    best=compare(bundle,3,3,maximize=True)[0][0]
    assert np.isclose(best,target,atol=1e-10)
    sign,report,duration=compare(bundle,3,3,decision_only=True)
    assert sign[0]==np.sign(expected) and report[0,5]<=report[0,4]
    for positions in [[0,1,2,3,4],[4,1,0,3,2,0,4,2]]:
        duplicate=bundle_for(matrix,logical,weights,picks[positions])
        actual=compare(duplicate,len(positions)-2,3)[0][0]
        assert np.isclose(expected,actual,atol=1e-10)
    neutral=np.pad(matrix,((0,1),(0,2)))
    neutral[-1,-2:]=1
    enlarged=bundle_for(neutral,np.r_[logical,0,0],np.r_[weights,2.4,1.3],np.c_[picks,np.ones((5,2),int)])
    assert np.isclose(expected,compare(enlarged,3,3)[0][0],atol=1e-10)
    for mode in (25,26,27):
        approx,record,elapsed=compare(bundle,3,mode,limit=12)
        if not np.isnan(approx[0]):
            assert record[0,4]<=12
            assert not np.isinf(approx[0]) or np.unique(bundle['predictions']).size==1
    return cuts


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    size=1500 if full else 12
    rng=np.random.default_rng(57133)
    results={'witness':witness(),'graphs':size,'cuts':sum(trial(rng) for index in range(size))}
    print(results)
    path=RESULTS/'benchmark'/('width_check.json' if full else 'width_smoke.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(results,indent=2),encoding='utf8')
