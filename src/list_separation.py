from experiment import np, RESULTS
from exact_mass import compare
from width_checks import bundle_for
from argparse import ArgumentParser
from fractions import Fraction
from functools import lru_cache
from math import isqrt,prod
import json


@lru_cache(None)
def pair_coefficients(pairs):
    primes=[]
    candidate=16*pairs+1
    while len(primes)<pairs:
        if all(candidate%divisor for divisor in range(3,isqrt(candidate)+1,2)):
            primes.append(candidate)
        candidate+=2
    coefficients=tuple(Fraction(prime-1,prime) for prime in primes)
    if pairs and pairs<=128:
        assert prod(coefficients)>Fraction(15,16)
    return coefficients


def graph(pairs,scale,swapped):
    nodes=3+2*pairs
    high,low=(.125,.75) if swapped else (.75,.125)
    links=[(0,1,1.25),(0,2,high),(1,2,low)]
    for step,coefficient in enumerate(pair_coefficients(pairs),1):
        right=2+2*step
        links.extend([(right-2,right-1,.001),(right-1,right,float(coefficient))])
    matrix=np.zeros((nodes,nodes+len(links)),np.uint8)
    matrix[:,:nodes]=np.eye(nodes,dtype=np.uint8)
    odds=np.full(matrix.shape[1],scale)
    for column,(first,second,coefficient) in enumerate(links,start=nodes):
        matrix[[first,second],column]=1
        odds[column]=scale**2*coefficient
    logical=np.zeros(len(odds),np.uint8)
    logical[[nodes,nodes+2]]=1
    assert np.max(matrix.sum(axis=1))<=4
    return matrix,logical,odds


def exact_list(matrix,logical,odds,syndrome=None):
    nodes=matrix.shape[0]
    edges=len(odds)-nodes
    chosen=((np.arange(1<<edges)[:,None]>>np.arange(edges))&1).astype(np.uint8)
    if syndrome is None:
        syndrome=np.ones(nodes,np.uint8)
    errors=np.column_stack([syndrome^((chosen@matrix[:,nodes:].T)%2),chosen])
    labels=errors@logical%2
    probabilities=np.prod(np.where(errors,odds,1.),axis=1)/np.prod(np.sort(1.+odds))
    order=np.argsort(-probabilities,kind='stable')
    masses=np.bincount(labels,weights=probabilities)
    return errors[order],probabilities[order],np.log(masses[0]/masses[1])


def core_ratio(scale,swapped):
    high,low=(.125,.75) if swapped else (.75,.125)
    first=1.+high+1.25*low*scale**2+1.25*high*low*scale**6
    second=1.25+low+(1.25+low)*high*scale**2
    return np.log(first/second)


def decision(matrix,logical,odds,picks,restricted):
    sample=bundle_for(matrix,logical,-np.log(odds),picks)
    ratio,profile,_=compare(sample,len(picks)-2,3,limit=16*len(odds),support_only=restricted)
    assert not np.isnan(ratio[0]) and profile[0,3]<=4 and profile[0,4]<=16*len(odds)
    return (-1. if sample['predictions'][1,0] else 1.)*ratio[0],int(profile[0,4])


def check(pairs,scale,enumerate_all):
    records=[]
    for swapped in [False,True]:
        matrix,logical,odds=graph(pairs,scale,swapped)
        nodes=len(matrix)
        top=np.zeros((2,len(odds)),np.uint8)
        top[:,2:nodes]=1
        top[:,nodes]=1
        if pairs:
            top[1,nodes-2:nodes]=0
            top[1,-1]=1
        else:
            top[1,:nodes]=1
            top[1,nodes]=0
        assert np.all((top@matrix.T)%2==1)
        ratio,updates=decision(matrix,logical,odds,top,False)
        assert abs(ratio-core_ratio(scale,swapped))<=np.log1p(.001)+1e-12
        margin=np.tanh(ratio/2)
        assert (margin<-.1 if swapped else margin>.1)
        size=1<<(pairs+1)
        if enumerate_all:
            errors,probabilities,exact=exact_list(matrix,logical,odds)
            assert np.all(np.diff(probabilities[:size+1])<0.)
            assert np.array_equal(top,errors[:2])
            assert abs(ratio-exact)<1e-10
            if not swapped:
                original=errors[:size].copy(),probabilities[:size].copy()
            else:
                assert np.array_equal(errors[:size],original[0])
                assert np.array_equal(probabilities[:size],original[1])
            restricted,_=decision(matrix,logical,odds,errors[:size],True)
            assert abs(restricted+np.log(1.25))<1e-10
        records.append(dict(pairs=pairs,scale=scale,swapped=swapped,detectors=nodes,edges=len(odds),
                            enumerated=enumerate_all,identical_prefix=size,posterior_difference=float(margin),
                            updates=updates,update_bound=16*len(odds)))
    return records


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    cases=([*range(8),10,32,128] if full else [0,1,2,10])
    rows=[row for scale in ([.2,.1,.05,.01,.001] if full else [.2]) for pairs in cases for row in check(pairs,scale,pairs<8)]
    destination=RESULTS/'benchmark'/('list_check.json' if full else 'list_smoke.json')
    destination.write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(len(rows),'instances; minimum absolute difference:',min(abs(row['posterior_difference']) for row in rows))
    print(rows[-1])
