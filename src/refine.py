from experiment import read_cache, cached, save_npz, np, run
from exact_mass import compare


DESIGNS={'seed':(0,3,False),'alt_only':(0,3,True),'narrow':(3,0,True),'closed':(3,1,True),
         'joint':(3,3,True),'no_alt':(4,3,False),'wide':(15,0,True),'deep':(15,3,True)}
LIMIT=65536


def compute(group,smoke):
    target=cached('smoke/refine' if smoke else 'refine',group)
    bundle=read_cache('candidates',('smoke-15/' if smoke else 'full-15/')+group)
    size=bundle['predictions'].shape[1]
    evidence=read_cache('evidence',group)
    base=evidence['base'][:size]
    assert np.array_equal(bundle['predictions'][0]^base,evidence['other'][:size])
    assert np.array_equal(bundle['predictions'][1],base)
    assert np.array_equal(bundle['predictions'][2:].T^base[:,None],evidence['oppose'][:size,:15])
    output={'us':(1e6*bundle['seconds']).astype(np.float32)}
    for name,design in DESIGNS.items():
        ratio,report,cost=compare(bundle,*design,limit=LIMIT)
        assert np.all(cost>=0) and np.all(report[:,0]>=report[:,1])
        output[name]=ratio.astype(np.float32)
        output[name+'_stats']=report[:,:5].astype(np.int32)
        output[name+'_us']=cost.astype(np.float32)
    save_npz(target,output)
    return group+' '+str([int(np.sum(np.isnan(output[name]))) for name in DESIGNS])


if __name__=='__main__':
    run(compute)
