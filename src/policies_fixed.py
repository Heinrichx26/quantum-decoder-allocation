from experiment import np
from posterior import likelihood


def choice(dissent,draws):
    total=dissent[np.arange(len(draws)),np.maximum(draws-1,0)]
    return (draws>0)&(2*total>draws)


def uniform(row,count):
    draws=np.full(len(row['disagree']),count,np.int16)
    return choice(row['dissent'],draws),draws,np.zeros(len(draws),bool)


def layered(row,prefix=4):
    dissent=row['dissent']
    first=dissent[:,prefix-1]
    conflict=(first>0)&(first<prefix)
    draws=np.where(conflict,dissent.shape[1],prefix)
    return choice(dissent,draws),draws,np.zeros(len(draws),bool)


def capacity(values,batch,slots,order,allowed=None):
    selected=np.zeros(len(values),bool)
    for start in range(0,len(values),batch):
        region=slice(start,start+batch)
        scores=values[region]
        rank=np.lexsort((order[region],-scores))
        mask=selected[region]
        mask[rank[:int(len(rank)*slots)]]=True
    if allowed is not None:
        selected&=allowed
    return selected


def prior_gate(row,batch,budget,order):
    dissent=row['dissent']
    conflict=row['disagree']
    selected=capacity(conflict.astype(float),batch,(budget-1)/dissent.shape[1],order,conflict)
    draws=selected.astype(np.int16)*dissent.shape[1]
    return choice(dissent,draws),draws,np.ones(len(draws),bool)


def two_stage_table(prior,first,alternate,last):
    members=prior.shape[-1]-1
    assert first<last<=members
    initial=prior if alternate else prior.sum(axis=0,keepdims=True)
    early=initial@likelihood(members)[first].T
    late=initial@likelihood(members)[last].T
    final_loss=late.min(axis=1)@likelihood(last)[first].T
    expected=(early.min(axis=1)-final_loss)/early.sum(axis=1)
    return (early[:,1]>early[:,0],late[:,1]>late[:,0],expected)


def two_stage(row,batch,budget,order,design,table):
    prefix,other,last=design
    dissent=row['dissent']
    initial,terminal,values=table
    state=row['disagree'].astype(int)*other
    observed=dissent[:,prefix-1] if prefix else np.zeros(len(state),int)
    scores=values[state,observed]
    selected=capacity(scores,batch,(budget-prefix-other)/(last-prefix),order,scores>1e-12)
    action=initial[state,observed]
    action[selected]=terminal[state[selected],dissent[selected,last-1]]
    return action,np.where(selected,last,prefix),np.full(len(state),bool(other))
