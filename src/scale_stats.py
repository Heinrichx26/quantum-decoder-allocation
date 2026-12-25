from experiment import RESULTS, read_cache, np
from scale import cases, label, PREDICTORS
from scipy.stats import binomtest
from argparse import ArgumentParser
import pandas as pd


REFERENCES=('matching','correlated','base','best17','five','union')


def compare(part,scope,rng,iterations):
    wrong=part[list(PREDICTORS)].to_numpy(np.int64)
    delta=wrong[:,:-1]-wrong[:,[-1]]
    summaries=[]
    draws=np.zeros((iterations,len(REFERENCES)))
    for indices in part.groupby(['rate','distance','basis']).indices.values():
        configurations,frequencies=np.unique(delta[indices],axis=0,return_counts=True)
        draws+=rng.multinomial(len(indices),frequencies/len(indices),size=iterations)@configurations
    lower,upper=np.quantile(draws,[.025,.975],axis=0)
    for col,other in enumerate(REFERENCES):
        saves=int((delta[:,col]>0).sum())
        losses=int((delta[:,col]<0).sum())
        probability=binomtest(saves,saves+losses).pvalue if saves+losses else 1.
        summaries.append(dict(scope=scope,reference=other,shots=len(part),errors=part.joint.sum(),baseline=part[other].sum(),
            net=saves-losses,low=lower[col],high=upper[col],rescues=saves,harms=losses,paired_p=probability,
            limited=part.joint_fallback.sum(),base_only=part.joint_base_only.sum(),members_disagree=part.members_disagree.sum(),
            shortened=part.joint_shortened.sum(),five_limited=part.five_fallback.sum(),
            mean_detectors=part.detectors.mean(),p99_detectors=part.detectors.quantile(.99)))
    return summaries


def run(stage):
    rows=[]
    rng=np.random.default_rng(26205)
    for rate,distance,basis in cases(stage):
        data=read_cache('scaling/'+stage,label(rate,distance,basis))
        for name in PREDICTORS:
            data[name]=data[name]!=data['truth']
        assert np.all(~data['joint_base_only']|data['joint_fallback'])
        assert np.array_equal(data['base'][data['joint_base_only']],data['joint'][data['joint_base_only']])
        frame=pd.DataFrame(data).assign(rate=rate,distance=distance,basis=basis)
        rows.append(frame)
    combined=pd.concat(rows,ignore_index=True)
    scopes={'all':combined}
    for names in [('rate',),('distance',),('rate','distance'),('rate','distance','basis')]:
        for group,part in combined.groupby(list(names)):
            key='_'.join(name+str(value) for name,value in zip(names,group))
            scopes[key]=part
    report=pd.DataFrame([record for scope,part in scopes.items() for record in compare(part,scope,rng,200 if stage=='smoke' else 8000)])
    tests=report.scope.str.match(r'^rate[0-9]+_distance[0-9]+$')
    report.loc[tests,'adjusted_p']=np.minimum(1.,report.loc[tests,'paired_p']*tests.sum())
    report.to_csv(RESULTS/'scaling'/stage/'paired.csv',index=False)
    print(report[tests&(report.reference=='union')][['scope','shots','errors','baseline','net','low','high','adjusted_p','limited','base_only','five_limited']].round(3).to_string(index=False))
    print(report.query('scope=="all"')[['reference','shots','errors','baseline','net','low','high']].to_string(index=False))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','held'])
    run(parser.parse_args().stage)
