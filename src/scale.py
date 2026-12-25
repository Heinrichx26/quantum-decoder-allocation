from experiment import np, RESULTS, DATA, cached, save_npz, read_cache
from transfer import geometry, prepare, collect_prepared, refine
from matching import solver, run_batch
from concurrent.futures import ProcessPoolExecutor,as_completed
from argparse import ArgumentParser
from time import perf_counter
import stim
import os


RATES=(4,8)
DISTANCES=(5,7,9,11)
BASES=('x','z')
PREDICTORS=('matching','correlated','base','best17','five','union','joint')


def cases(stage):
    designs=[(rate,distance,basis) for rate in RATES for distance in DISTANCES for basis in BASES]
    if stage=='smoke':
        designs=[(4,5,'x'),(4,9,'z'),(8,7,'x'),(8,11,'z')]
    return sorted(designs,key=lambda row:-(row[0]*row[1]**3))


def label(rate,distance,basis):
    return f'p{rate:03}_d{distance:02}_{basis}'


def generate(rate,distance,basis,stage):
    size=200 if stage=='smoke' else 10000
    seed=3659182+1000*rate+distance*10+int(basis=='z')+100000*int(stage=='held')
    probability=rate/1000.
    path=DATA.parent/'scaling'/stage/(label(rate,distance,basis)+'.npz')
    code=stim.Circuit.generated('surface_code:rotated_memory_'+basis,distance=distance,rounds=distance,
        after_clifford_depolarization=probability,before_round_data_depolarization=probability,
        after_reset_flip_probability=probability,before_measure_flip_probability=probability)
    if path.exists():
        with np.load(path) as saved:
            assert str(saved['circuit'])==str(code) and int(saved['seed'])==seed and len(saved['truth'])==size
            return code,saved['packed'],saved['truth']
    packed,observed=code.compile_detector_sampler(seed=seed).sample(size,separate_observables=True,bit_packed=True)
    assert observed.shape==(size,1) and (observed<=1).all()
    save_npz(path,dict(circuit=str(code),seed=seed,stim=stim.__version__,packed=packed,truth=observed[:,0]))
    return code,packed,observed[:,0]


def decode_batch(name,packed,settings,small):
    bundle=collect_prepared(name,packed,15,*settings,alternate_member=16)
    votes=bundle['predictions']
    scores=np.add.reduceat(np.r_[bundle['weights'][bundle['columns']],0.],bundle['rows'][:-1])
    scores[np.diff(bundle['rows'])==0]=0.
    result=dict(base=votes[1],best17=votes[np.argmin(scores.reshape(votes.shape),axis=0),np.arange(len(packed))],
                members_disagree=(votes!=votes[1]).any(axis=0))
    for key,depth in [('five',5),('union',17),('joint',17)]:
        current=refine(bundle,depth,support=key=='union',incremental=True)
        if small:
            check=refine(bundle,depth,support=key=='union')
            assert np.array_equal(check['odds'],current['odds'],equal_nan=True)
        result[key]=current['pred']
        for tag in ('shortened','fallback','base_only'):
            result[key+'_'+tag]=current[tag]
    return result


def simulate(case,stage):
    rate,distance,basis=case
    name=label(*case)
    begin=perf_counter()
    folder='scaling/'+stage
    path=cached(folder,name)
    code,packed,truth=generate(*case,stage)
    if path.exists() and stage=='held':
        saved=read_cache(folder,name)
        assert np.array_equal(saved['truth'],truth)
        return name+' cached'
    model=code.detector_error_model(decompose_errors=True)
    setup=prepare(geometry(model))
    results=dict(truth=truth,detectors=np.bitwise_count(packed).sum(axis=1))
    for correlated,key in [(False,'matching'),(True,'correlated')]:
        results[key]=run_batch(solver(model,correlated),packed,correlated)[0][:,0]
    pieces=[]
    for start in range(0,len(packed),1000):
        pieces.append(decode_batch(name,packed[start:start+1000],setup,stage=='smoke'))
    for key in pieces[0]:
        results[key]=np.concatenate([part[key] for part in pieces])
    assert all((results[key]<=1).all() and results[key].shape==truth.shape for key in PREDICTORS)
    save_npz(path,results)
    errors=[int((results[key]!=truth).sum()) for key in PREDICTORS]
    return (name,errors,int(results['joint_fallback'].sum()),int(results['joint_base_only'].sum()),round(perf_counter()-begin,1))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    designs=cases(args.stage)
    workers=min(args.workers,len(designs),max(1,(os.cpu_count() or 2)//2))
    print(PREDICTORS,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        pending=[pool.submit(simulate,case,args.stage) for case in designs]
        for job in as_completed(pending):
            print(job.result(),flush=True)
