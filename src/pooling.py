from experiment import cached, save_npz, read_cache, sample_groups, np, load
from harmony import parameters, graph, stim, decode, zlib, argparse, ProcessPoolExecutor, as_completed, os


def reference(structure,params,events,extra,verify_tie=False):
    import pymatching
    from scipy.optimize import linear_sum_assignment
    left,right,obs,first,second,offsets,linked,changed=params
    colors,single,gains=extra
    ids={(int(src),int(dst)):index for index,(src,dst) in enumerate(zip(left,right))}
    def solve(weights,row,bit=None):
        engine=pymatching.Matching()
        for src,dst,weight,logical in zip(left,right,weights,obs):
            if bit is not None and logical:
                assert dst<0
                dst=len(row)
            if dst<0:
                engine.add_boundary_edge(src,weight=weight/100000)
            else:
                engine.add_edge(src,dst,weight=weight/100000)
        selected=[]
        for src,dst in engine.decode_to_edges_array(row if bit is None else np.r_[row,bit]):
            if src==len(row):
                src,dst=dst,-1
            if dst==len(row):
                dst=-1
            selected.append(ids[(src,dst) if dst==-1 or src<dst else (dst,src)])
        return selected
    for row in events:
        altered=second.copy()
        for edge in solve(first,row):
            subset=slice(offsets[edge],offsets[edge+1])
            np.minimum.at(altered,linked[subset],changed[subset])
        used=solve(altered,row)
        if verify_tie:
            weights=[altered[solve(altered,row,bit)].sum() for bit in (0,1)]
            assert weights[0]==weights[1]==altered[used].sum()
        score=single[used].sum()
        benefit=np.zeros((len(used),len(used)))
        for index,edge in enumerate(used):
            if colors[edge]==1:
                continue
            for item in range(offsets[edge],offsets[edge+1]):
                if linked[item] in used:
                    benefit[index,used.index(linked[item])]=max(0.,gains[item])
        score-=benefit[linear_sum_assignment(benefit,maximize=True)].sum()
        yield score


def compute(group,start,small):
    key=group+'-'+str(start)
    path=cached('smoke/pooling' if small else 'pooling',key)
    if path.exists() and not small:
        return key+' cached'
    raw=load(group,'detectors')
    dem=stim.DetectorErrorModel(raw['base_dem'].tobytes().decode())
    events=np.unpackbits(raw['detection_events'][:600 if small else None],axis=1,bitorder='little')
    structure,extra=graph(dem,with_scores=True)
    reference_votes=read_cache('harmony',key)['votes']
    scores=[]
    times=[]
    ties=[]
    for offset in range(4):
        index=start+offset
        params=parameters(structure,zlib.crc32(group.encode())+index if index else 0)
        pred,elapsed,likelihood=decode(params,events,extra)
        mismatch=np.flatnonzero(pred!=reference_votes[offset,:len(events)])
        if len(mismatch):
            check=list(reference(structure,params,events[mismatch],extra,verify_tie=True))
            assert np.allclose(check,likelihood[mismatch],atol=1e-7)
            ties.extend((offset,int(shot)) for shot in mismatch)
        assert np.isfinite(likelihood).all()
        if small and index==1:
            reference_score=np.array(list(reference(structure,params,events[:12],extra)))
            assert np.allclose(reference_score,likelihood[:12],atol=1e-7)
        times.append(elapsed)
        scores.append(likelihood)
    content={'nll':np.array(scores,np.float32),'us':np.array(times)}
    if ties:
        content['ties']=np.asarray(ties,np.int32)
    save_npz(path,content)
    return key+' '+str(np.round(np.mean(times),1))


def scores_for(group,disagreement=None):
    pieces=[read_cache('pooling',group+'-'+str(start)) for start in range(0,52,4)]
    if disagreement is not None:
        for index,part in enumerate(pieces):
            for offset,shot in part.get('ties',[]):
                member=index*4+offset
                assert member>0
                disagreement[shot,member-1]^=1
    return tuple(np.concatenate([part[field] for part in pieces]) for field in ('nll','us'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('smoke','all'),default='smoke')
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    small=args.stage=='smoke'
    cases=sample_groups(args.stage)
    with ProcessPoolExecutor(min(len(cases),args.workers,max(1,os.cpu_count()//2))) as pool:
        jobs=[pool.submit(compute,group,start,small) for group in cases for start in ([0] if small else range(0,52,4))]
        for index,job in enumerate(as_completed(jobs),1):
            msg=job.result()
            if small or index%50==0 or index==len(jobs):
                print(index,msg,flush=True)
