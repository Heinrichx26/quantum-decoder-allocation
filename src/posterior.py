from experiment import config, np
from scipy.stats import hypergeom
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d


@lru_cache(maxsize=4)
def likelihood(members):
    final=np.arange(members+1)
    return [hypergeom.pmf(np.arange(draws+1)[:,None],members,final,draws) for draws in range(members+1)]


def cohort(group):
    _,distance,_,depth=config(group)
    return distance,min(depth,30)


def histogram(row):
    members=row['dissent'].shape[1]
    counts=np.zeros((2,2,members+1))
    np.add.at(counts,(row['disagree'].astype(int),row['wrong'].astype(int),row['dissent'][:,-1]),1)
    return counts


def fit(training):
    groups={}
    for group,row in training:
        key=cohort(group)
        groups[key]=groups.get(key,0)+histogram(row)
    return groups


def estimate(groups,key,pooling=0.15,sigma=1.5):
    local=groups[key]
    pooled=sum(groups.values())
    counts=(1-pooling)*local+pooling*pooled*local.sum()/pooled.sum()
    smooth=gaussian_filter1d(counts,sigma,axis=-1,mode='reflect') if sigma else counts
    return (smooth+0.1)/(smooth.sum()+0.1*smooth.size)


class Beliefs:
    def __init__(self,prior,goal='actual'):
        self.members=prior.shape[2]-1
        if goal=='majority':
            majority=np.arange(self.members+1)>self.members//2
            prior=prior.sum(axis=1)[:,None,:]*np.array([~majority,majority])[None,:,:]
        self.risk=[]
        self.flip=[]
        self.dissent=[]
        self.disagreement=[]
        self.mass=[]
        for draws,prob in enumerate(likelihood(self.members)):
            joint=prior@prob.T
            combined=np.concatenate((joint,joint.sum(axis=0,keepdims=True)))
            mass=combined.sum(axis=1)
            assert np.allclose(mass[2].sum(),1)
            posterior=combined[:,1]/mass
            self.risk.append(np.minimum(posterior,1-posterior))
            self.flip.append(posterior>0.5)
            self.disagreement.append(mass[1]/mass[2])
            self.mass.append(mass)
            if draws<self.members:
                totals=prior.sum(axis=1)
                totals=np.vstack((totals,totals.sum(axis=0)))
                left=(np.arange(self.members+1)-np.arange(draws+1)[:,None])/(self.members-draws)
                self.dissent.append(np.clip(totals@(prob*left).T/mass,0,1))
        for draws,prob in enumerate(self.dissent):
            combined=np.zeros((3,draws+2))
            combined[:,:-1]+=self.mass[draws]*(1-prob)
            combined[:,1:]+=self.mass[draws]*prob
            assert np.allclose(combined,self.mass[draws+1])
