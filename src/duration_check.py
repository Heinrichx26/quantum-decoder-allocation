from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from time import perf_counter
import os

from experiment import DATA, RESULTS, cached, catalog, config, load, np, read_cache, save_npz
from records import acquire, path_for
from candidates import source, collect_prepared
from transfer import refine, MODE, LIMIT
from transfer_stats import pd, summarize


RUNS=(('five',5,False),('union',17,True),('joint',17,False))
REFERENCES=('union','libra','harmony','five','base')


def groups(small):
    work=sorted([name for name in catalog() if config(name)[3]==70],key=lambda name:(-config(name)[1],name))
    assert len(work)==28 and len({config(name)[0] for name in work})==14
    return work[:1] if small else work


def process(group,stage):
    small=stage=='smoke'
    start=perf_counter()
    index=np.arange(100) if small else np.arange(46000,50000)
    path=cached('duration/'+stage,group)
    if not small and path.exists():
        previous=read_cache('duration/'+stage,group)
        assert np.array_equal(previous['shot'],index) and previous['mode']==MODE and previous['limit']==LIMIT
        return group,'cached'
    packed,*setup=source(group)
    raw=load(group)
    out={key:raw[key][index] for key in ('truth','libra','harmony')}
    out.update(shot=index,mode=MODE,limit=LIMIT)
    pieces=[]
    for begin in range(0,len(index),500):
        bundle=collect_prepared(group,packed[index[begin:begin+500]],15,*setup)
        predictions={'base':bundle['predictions'][1]}
        for label,count,support in RUNS:
            result=refine(bundle,count,support=support,incremental=True)
            if small:
                reference=refine(bundle,count,support=support)
                assert np.array_equal(result['odds'],reference['odds'],equal_nan=True)
            predictions[label]=result['pred']
            for flag in ('shortened','fallback','base_only'):
                predictions[label+'_'+flag]=result[flag]
        pieces.append(predictions)
    out.update({key:np.concatenate([part[key] for part in pieces]) for key in pieces[0]})
    if small:
        from stream_trace import prepare, PROFILE
        packed,size,arrays,owners=prepare(group)
        selected=np.ascontiguousarray(packed[index])
        traces=np.full((len(selected),22),np.nan)
        assert not PROFILE(*size,len(selected),selected.shape[1],*[item.ctypes.data for item in [*arrays,selected,traces]])
        assert np.array_equal(out['base'],traces[:,11])
        for label,column in [('five',18),('joint',20),('union',21)]:
            assert np.array_equal(out[label],out['base']^(traces[:,column]<0))
    assert all(out[name].shape==index.shape and np.isin(out[name],[0,1]).all() for name in ('joint',*REFERENCES))
    save_npz(path,out)
    return group,'shots',len(index),'fallback',int(out['joint_fallback'].sum()),'seconds',round(perf_counter()-start,1)


def report(stage):
    small=stage=='smoke'
    width=25 if small else 250
    pairs=[('joint',key) for key in REFERENCES]
    frames=[]
    for group in groups(small):
        patch,distance,basis,rounds=config(group)
        out=read_cache('duration/'+stage,group)
        assert np.array_equal(out['truth'],load(group)['truth'][out['shot']])
        wrong={key:out[key]!=out['truth'] for key in ('joint',*REFERENCES)}
        columns=dict(wrong)
        for key in REFERENCES:
            columns['joint_fix_'+key]=wrong[key]&~wrong['joint']
            columns['joint_loss_'+key]=~wrong[key]&wrong['joint']
        for name in out:
            if name.endswith(('_fallback','_shortened','_base_only')):
                columns[name]=out[name]
        table=pd.DataFrame({key:values.reshape(-1,width).sum(axis=1) for key,values in columns.items()})
        frames.append(table.assign(group=group,patch=patch,distance=distance,basis='XZ'[basis],rounds=rounds,
                                   start=out['shot'][::width],shots=width))
    blocks=pd.concat(frames,ignore_index=True)
    assert blocks.shots.sum()==(100 if small else 112000)
    summary=pd.concat([summarize(blocks,pairs,chunk,200 if small else 10000) for chunk in (1,4)])
    folder=RESULTS/'duration'/stage
    blocks.to_csv(folder/'blocks.csv',index=False)
    summary.to_csv(folder/'paired.csv',index=False)
    print(summary.query('scope=="all" and block==block.max()').round(1).to_string(index=False))
    print(blocks.groupby('distance')[['shots','joint','union','libra','joint_shortened','joint_fallback','joint_base_only']].sum().to_string())


def run(stage,workers):
    small=stage=='smoke'
    todo=groups(small)
    tail=(DATA/'central_directory.bin').read_bytes()
    count=min(len(todo),workers,max(1,(os.cpu_count() or 2)//4))
    if small:
        acquire(tail,todo[0],True)
        print(*process(todo[0],stage),flush=True)
    else:
        with ThreadPoolExecutor(min(3,count)) as network,ProcessPoolExecutor(count) as pool:
            pending={network.submit(acquire,tail,group,True):group for group in todo}
            outputs=[]
            for job in as_completed(pending):
                group=job.result()
                assert path_for(group,'detectors').exists()
                outputs.append(pool.submit(process,group,stage))
                print('acquired',len(outputs),group,flush=True)
            for job in as_completed(outputs):
                print(*job.result(),flush=True)
    report(stage)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.stage,args.workers)
