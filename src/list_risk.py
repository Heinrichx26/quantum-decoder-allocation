from experiment import RESULTS, np
from list_separation import decision, exact_list, graph, pair_coefficients
from fractions import Fraction
from itertools import product
from argparse import ArgumentParser
import json
import math


def certify_constants():
    scale=Fraction(1,5)
    bridge=Fraction(1,1000)
    common=Fraction(5,4)
    dominant=Fraction(3,4)
    small=Fraction(1,8)
    retained=1-Fraction(1,16)
    omitted=max(dominant,common*bridge,common*scale**2)
    assert common*retained>1 and retained>omitted
    core=[]
    margins=[]
    for left,right in [(dominant,small),(small,dominant)]:
        even=1+left+common*right*scale**2+common*left*right*scale**6
        odd=common+right+(common+right)*left*scale**2
        normalizer=(1+scale)**3*(1+common*scale**2)*(1+left*scale**2)*(1+right*scale**2)
        core.append((even+odd)*scale**3/(normalizer*(1+bridge*scale**2)))
        winner,other=(even,odd) if left>right else (odd,even)
        margins.append((winner-(1+bridge)*other)/(winner+(1+bridge)*other))
    assert core[0]==core[1] and min(core)>Fraction(27,2000)
    assert min(margins)>Fraction(1,10)
    single=scale/(1+scale)
    weakest=Fraction(15,16)*scale**2
    pair=min((single**2+weakest*(1-single)**2)/(1+weakest),single*(1-single))
    assert pair>Fraction(1,20)
    return dict(retained_min=float(retained),omitted_max=float(omitted),core_lower=float(min(core)),
                pair_lower=float(pair),margin_lower=float(min(margins)),risk_factor=float(min(core)*min(margins)/2))


def fixed_tail_check(pairs):
    total=0.
    largest=0
    smallest=1.
    weighted=0.
    for tail in product([0,1],repeat=2*pairs):
        syndrome=np.asarray((1,1,1)+tail,np.uint8)
        successes=sum(first*second for first,second in zip(tail[::2],tail[1::2]))
        size=1<<(1+successes)
        largest=max(largest,size)
        for swapped in [False,True]:
            matrix,logical,odds=graph(pairs,.2,swapped)
            errors,scores,exact=exact_list(matrix,logical,odds,syndrome)
            assert np.all(np.diff(scores[:size+1])<0)
            assert np.all(errors[:size,len(matrix)+1:len(matrix)+3]==0)
            if not swapped:
                original=errors[:size],scores[:size],scores.sum()
                total+=scores.sum()
                if successes>=math.ceil(pairs/40):
                    weighted+=scores.sum()
            else:
                assert np.array_equal(original[0],errors[:size])
                assert np.array_equal(original[1],scores[:size])
                assert math.isclose(original[2],scores.sum(),rel_tol=1e-12)
            local,_=decision(matrix,logical,odds,errors[:2],False)
            restricted,_=decision(matrix,logical,odds,errors[:size],True)
            assert abs(restricted+np.log(1.25))<1e-10
            assert (local<0)==(exact<0)==swapped
            smallest=min(smallest,abs(np.tanh(local/2)),abs(np.tanh(exact/2)))
    assert total>.0135 and smallest>.1
    if pairs:
        assert abs(event_mass(pairs)['probability']-weighted)<1e-12
    return dict(pairs=pairs,syndromes=4**pairs,mass=float(total),event_probability=float(weighted),
                max_prefix=largest,min_margin=float(smallest))


def event_mass(pairs):
    scale=.2
    bridge=scale**2*.001
    on=bridge/(1+bridge)
    matrix,logical,odds=graph(0,scale,False)
    core=[]
    for active in (0,1):
        syndrome=np.array([1,1,1-active],np.uint8)
        core.append(exact_list(matrix,logical,odds,syndrome)[1].sum())
    current=np.array([[(1-on)*core[0]],[on*core[1]]])
    single=scale/(1+scale)
    for step,coefficient in enumerate(pair_coefficients(pairs),1):
        weight=scale**2*float(coefficient)
        link=weight/(1+weight)
        hit=np.array([[single**2,single*(1-single)],[single*(1-single),(1-single)**2]])
        hit=(1-link)*hit+link*hit[::-1,::-1]
        assert hit.min()>.05
        next_bridge=np.array([1-on,on]) if step<pairs else np.array([1.,0.])
        transfer=np.zeros((2,step+1))
        transfer[:,:-1]=((1-hit).T*next_bridge[:,None])@current
        transfer[:,1:]+=(hit.T*next_bridge[:,None])@current
        current=transfer
    threshold=math.ceil(pairs/40)
    certified=.0135*(-math.expm1(-pairs/160))
    probability=float(current[:,threshold:].sum())
    assert probability>=certified
    return dict(pairs=pairs,threshold=threshold,log2_shared_count=1+threshold,
                probability=probability,lower_bound=certified,excess_risk_lower=certified*.05,
                union_excess_risk_lower=certified*.1)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    constants=certify_constants()
    checked=[fixed_tail_check(pairs) for pairs in range(5 if full else 2)]
    events=[event_mass(pairs) for pairs in ([1,2,4,40,160,400,1600] if full else [1,40])]
    destination=RESULTS/'benchmark'/('risk_check.json' if full else 'risk_smoke.json')
    destination.write_text(json.dumps(dict(constants=constants,checks=checked,events=events),indent=2),encoding='utf8')
    print(constants,checked[-1],events[-1])
