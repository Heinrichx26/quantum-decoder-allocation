from experiment import np, cached, save_npz, read_cache, RESULTS
from sycamore_data import ARCHIVE, ZipFile
from physical_model import geometry, prepare
from candidates import collect_prepared
from exact_mass import compare,brute
from shorten import ATTEMPTS, LIMIT, subset
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter
import stim
import argparse
import os
import re


PUBLIC=('pymatching','correlated_matching','belief_matching','tensor_network_contraction')
MODE=4+3*(ATTEMPTS-1)
CALIBRATION=('pij_from_odd_for_even','pij_from_even_for_odd')


def groups():
    with ZipFile(ARCHIVE) as archive:
        return sorted([item[:-1] for item in archive.namelist() if item.startswith('surface') and item.endswith('/')])


def describe(group):
    basis,distance,rounds,patch=re.fullmatch(r'surface_code_b([XZ])_d([0-9]+)_r([0-9]+)_center_([0-9]+_[0-9]+)',group).groups()
    return dict(group=group,basis=basis,distance=int(distance),rounds=int(rounds),patch=patch)


def refine(bundle,count,support=False,maximize=False,seed=False,incremental=False):
    odds,stats,cost=compare(bundle,count-2,MODE,alternate=not seed,limit=LIMIT,support_only=support,maximize=maximize,incremental=incremental)
    failed=np.isnan(odds)
    assert np.all(stats[~failed,4]<=LIMIT)
    if failed.any() and not seed:
        small=subset(bundle,np.flatnonzero(failed),count)
        odds[failed],_,second=compare(small,count-2,0,limit=LIMIT,maximize=maximize)
        cost[failed]+=second
    return dict(pred=bundle['predictions'][1]^(odds<0),fallback=failed,base_only=np.isnan(odds),
                shortened=stats[:,5]>0,us=cost,odds=odds.astype(np.float32))


def verify_raw(read,shots,packed,truth):
    circuit=stim.Circuit(read('circuit_ideal.stim').decode())
    def unpack(name,width):
        raw=np.frombuffer(read(name+'.b8'),np.uint8).reshape(50000,-1)[shots]
        return np.unpackbits(raw,axis=1,bitorder='little',count=width).astype(bool)
    det,obs=circuit.compile_m2d_converter().convert(measurements=unpack('measurements',circuit.num_measurements),
        sweep_bits=unpack('sweep',circuit.num_sweep_bits),separate_observables=True)
    assert np.array_equal(np.packbits(det,axis=1,bitorder='little'),packed)
    assert np.array_equal(obs[:,0],truth)


def evaluate(bundle,smoke=False):
    store={'base':bundle['predictions'][1],'times':bundle['seconds'].T*1e6}
    for name,count,options in [('single',2,dict(seed=True)),('five',5,{}),('union',17,dict(support=True)),
            ('minimum',17,dict(maximize=True)),('joint',17,{})]:
        answer=refine(bundle,count,**options)
        for field,value in answer.items():
            store[name if field=='pred' else name+'_'+field]=value
    if smoke:
        checked=0
        for shot in range(min(100,len(store['base']))):
            expected=brute(bundle,15,3,shot,max_bits=12)
            if expected is not None:
                assert np.isclose(expected,store['joint_odds'][shot],atol=1e-6)
                checked+=1
        return store,checked
    return store,0


def process(group,stage,sample,prior='pij'):
    start=perf_counter()
    smoke=stage=='smoke'
    path=cached('transfer/'+stage+'/'+prior,group)
    if not smoke and path.exists():
        assert len(read_cache('transfer/'+stage+'/'+prior,group)['truth'])==sample
        return group+' cached'
    shots=np.arange(sample) if smoke else np.arange(50000-sample,50000)
    with ZipFile(ARCHIVE) as archive:
        def read(name):
            return archive.read(group+'/'+name)
        def bits(name):
            raw=np.frombuffer(read(name+'.01'),np.uint8).reshape(50000,2)
            assert np.all(raw[:,1]==10) and np.all(np.isin(raw[:,0],[48,49]))
            return raw[shots,0]-48
        store=dict(shot=shots,truth=bits('obs_flips_actual'))
        for name in PUBLIC:
            store[name]=bits('obs_flips_predicted_by_'+name)
        packed=np.frombuffer(read('detection_events.b8'),np.uint8).reshape(50000,-1)[shots]
        verify_raw(read,shots,packed,store['truth'])
        geometry_data=geometry(stim.DetectorErrorModel(read('circuit_detector_error_model.dem').decode()))
        checks=0
        models=CALIBRATION if prior=='pij' else (None,)
        for parity,model in enumerate(models):
            indices=np.flatnonzero(shots%len(models)==parity)
            setup=prepare(geometry_data,stim.DetectorErrorModel(read(model+'.dem').decode()) if model else None)
            store['floor_'+str(parity)]=np.sum(setup[3].priors<=1e-15)
            bundle=collect_prepared(group,packed[indices],15,*setup,alternate_member=16)
            local,checked=evaluate(bundle,smoke)
            checks+=checked
            for key,values in local.items():
                if key not in store:
                    store[key]=np.empty((len(shots),*values.shape[1:]),values.dtype)
                store[key][indices]=values
    save_npz(path,store)
    errors=[int(np.count_nonzero(store[name]!=store['truth'])) for name in ('base','union','joint',*PUBLIC[2:])]
    return f'{group} {errors} limited {store["joint_fallback"].sum()} enumerated {checks} seconds {perf_counter()-start:.2f}'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--prior',choices=['pij','circuit'],default='pij')
    args=parser.parse_args()
    smoke=args.stage=='smoke'
    work=groups()
    assert len(work)==130
    if smoke:
        work=[name for name in work if name.endswith(('center_3_5','center_5_5')) and describe(name)['rounds'] in (1,13,25) and describe(name)['basis']==('X' if describe(name)['distance']==3 else 'Z')]
    sample=400 if smoke else 4000
    with ProcessPoolExecutor(min(len(work),args.workers,max(1,(os.cpu_count() or 2)//2))) as pool:
        jobs=[pool.submit(process,group,args.stage,sample,args.prior) for group in work]
        for index,job in enumerate(as_completed(jobs),1):
            result=job.result()
            if smoke or index%10==0:
                print(index,result,flush=True)
