from experiment import np, RESULTS, config, sample_groups, read_cache, split, selection
from candidates import source
from harmony import decode, parameters, zlib
from exact_mass import compare
from shorten import LIMIT, ATTEMPTS, subset
from time import perf_counter_ns
import argparse
import pandas as pd


def evaluate(group,small,support=False):
    distance,basis,rounds=config(group)[1:]
    packed,structure,extra,alternate,matrices,mapping=source(group)
    physical=matrices.check_matrix.tocsc()
    quality=np.log((1-matrices.priors)/matrices.priors)
    logical=matrices.observables_matrix.toarray()[0]
    choices=[parameters(alternate,0),parameters(structure,0)]
    choices.extend(parameters(structure,zlib.crc32(group.encode())+index) for index in range(1,52))
    size=40 if small else 500
    part='test' if split(group)=='familiar' else split(group)
    initial=selection(group,part).start or 0
    start=initial if small else initial+2500
    raw=packed[start:start+size]
    bundle=read_cache('contraction/held',group)
    evidence=read_cache('evidence',group)
    mass=read_cache('refine',group)
    width=min(len(structure[0]),2*int(np.max(np.bitwise_count(raw).sum(axis=1)))+40)
    buffer=np.empty((size,width),np.int32)
    lengths=np.empty(size,np.int32)
    def measure(name,trial):
        passes={'bounded5':5,'bounded17':17,'best5':5,'best17':17,'best51':51,'vote51':51,'layer4_51':51,'union17':17,'union5':5}[name]
        restricted=name.startswith('union')
        traced=restricted or name.startswith('bounded')
        scoring=name!='vote51'
        adaptive=name=='layer4_51'
        begin=perf_counter_ns()
        events=np.unpackbits(raw,axis=1,bitorder='little')
        answers=[]
        costs=[]
        rows=[]
        sizes=[]
        microseconds=np.zeros(size)
        keep=np.arange(size)
        for pos,params in enumerate(choices[2:] if passes==51 else choices[:passes]):
            if adaptive and pos==4:
                keep=np.flatnonzero((np.asarray(answers)!=answers[0]).any(axis=0))
                if len(keep)==0:
                    break
                events=events[keep]
            info=decode(params,events,extra if scoring else None,(buffer,lengths) if traced else None)
            microseconds[keep]+=info[1]
            votes=np.zeros(size,np.uint8)
            votes[keep]=info[0]
            answers.append(votes)
            if scoring:
                cost=np.full(size,np.inf)
                cost[keep]=info[2]
                costs.append(cost)
            if traced:
                sizes.append(lengths.copy())
                rows.append(mapping[buffer[np.arange(width)<lengths[:,None]]])
        answers=np.asarray(answers)
        fallback=0
        if traced:
            data=dict(rows=np.r_[0,np.cumsum(np.concatenate(sizes))].astype(np.int32),columns=np.concatenate(rows).astype(np.int32),
                      logical=logical,weights=quality,predictions=answers,det_offsets=physical.indptr,det_rows=physical.indices)
            odds,stats,elapsed=compare(data,passes-2,4+3*(ATTEMPTS-1),limit=LIMIT,support_only=restricted)
            microseconds+=elapsed
            failed=np.flatnonzero(np.isnan(odds))
            fallback=len(failed)
            if fallback:
                compact=subset(data,failed,passes)
                odds[failed],profile,duration=compare(compact,passes-2,0,limit=LIMIT)
                microseconds[failed]+=duration
            output=answers[1]^(odds<0)
        elif scoring:
            output=answers[np.argmin(costs,axis=0),np.arange(size)]
        else:
            output=answers.sum(axis=0)>passes/2
        elapsed=(perf_counter_ns()-begin)*1e-3
        local=slice(start-initial,start-initial+size)
        entry=slice(start,start+size)
        if traced:
            key,backup=('joint','narrow') if passes==5 else ('deep','wide')
            saved=mass[backup][entry] if restricted else bundle[key][local]
            reference=evidence['base'][entry]^(np.where(np.isnan(saved),mass[backup][entry],saved)<0)
            assert np.array_equal(output,reference)
        if passes==51:
            assert np.array_equal(answers[:4].T,evidence['oppose'][entry,:4]^evidence['base'][entry,None])
        errors=np.count_nonzero(output!=evidence['base'][entry]^evidence['wrong'][entry])
        return dict(group=group,distance=distance,basis=basis,rounds=rounds,method=name,trial=trial,shots=size,errors=errors,
                    first=start,fallback=fallback,batch_us=elapsed/size,kernel_us=microseconds.mean(),kernel_p99=np.quantile(microseconds,.99),
                    calls=(4+47*len(keep)/size if adaptive else passes))
    decode(choices[0],np.unpackbits(raw[:4],axis=1,bitorder='little'),extra)
    rng=np.random.default_rng(1317)
    names=['bounded5','bounded17','best5','best17','best51','vote51','layer4_51']
    if support:
        names=['union5','bounded5','union17','bounded17']
    return [measure(name,trial) for trial in range(1 if small else 3) for name in rng.permutation(names)]


def run(small,support=False):
    work=sample_groups('smoke') if small else [group for group in sample_groups('all') if config(group)[0] in ['d3_at_q4_5','d5_at_q4_7','d7_at_q6_7']]
    results=[]
    path=RESULTS/'benchmark'/('smoke' if small else 'held')/('support_timing.csv' if support else 'timing.csv')
    for group in work:
        results.extend(evaluate(group,small,support))
        pd.DataFrame(results).to_csv(path,index=False)
        print(group,flush=True)
    print(pd.DataFrame(results).groupby(['method'])[['batch_us','kernel_us','kernel_p99','calls']].mean().round(2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--support',action='store_true')
    args=parser.parse_args()
    run(not args.full,args.support)
