from experiment import np, config
from numba import njit
from heapq import heappush,heappop


BINS=np.array([0.25,0.5,1.,2.,3.,5.,8.,np.inf])
STEPS=np.array([3,12],np.int64)


def resolve(mass):
    short=mass['alt_only']
    mid=np.where(np.isnan(mass['joint']),mass['narrow'],mass['joint'])
    last=np.where(np.isnan(mass['deep']),mass['wide'],mass['deep'])
    return np.stack([short,mid,last],axis=1)


def state(group,odds,alt,stage):
    distance=config(group)[1]
    position=np.searchsorted(BINS,np.abs(odds[:,stage]),side='right')
    position[np.isnan(odds[:,stage])]=9
    side=alt.astype(np.int64)
    changed=(odds[:,stage]<0)!=(odds[:,0]<0)
    return position+10*side+20*changed+40*((distance-3)//2)


def train(data,penalty=20.):
    pairs=np.zeros((120,120))
    gains=np.zeros((2,120))
    for group,odds,other,wrong in data:
        initial,mid=[state(group,odds,other,stage) for stage in (0,1)]
        errors=((odds<0)!=wrong[:,None]).astype(float)
        np.add.at(pairs,(initial,mid),1)
        np.add.at(gains[0],initial,errors[:,0]-errors[:,1])
        np.add.at(gains[1],mid,errors[:,1]-errors[:,2])
    counts=np.stack([pairs.sum(axis=1),pairs.sum(axis=0)])
    pooled=gains.reshape(2,3,40).sum(axis=1)/(counts.reshape(2,3,40).sum(axis=1)+1.)
    mean=(gains+penalty*np.tile(pooled,(1,3)))/(counts+penalty)
    conditional=pairs/np.maximum(counts[0,:,None],1.)
    future=np.maximum(mean[1]/STEPS[1],0.)
    low=np.zeros(120)
    high=np.ones(120)
    for iteration in range(40):
        price=(low+high)/2
        value=mean[0]-price*STEPS[0]+(conditional*np.maximum(0.,mean[1]-price[:,None]*STEPS[1])).sum(axis=1)
        low=np.where(value>0,price,low)
        high=np.where(value>0,high,price)
    return {'index':np.stack([low,future]),'myopic':np.maximum(mean/STEPS[:,None],0.),'count':counts,
            'gain':mean,'transition':conditional}


def service(mass):
    elapsed=mass['us']
    short=elapsed[:2].sum(axis=0)+mass['alt_only_us']
    mid=elapsed[2:5].sum(axis=0)+mass['joint_us']+np.isnan(mass['joint'])*mass['narrow_us']
    deep=elapsed[5:17].sum(axis=0)+mass['deep_us']+np.isnan(mass['deep'])*mass['wide_us']
    return np.column_stack([short,mid,deep]).astype(np.float64)


@njit
def dispatch(initial,second,service_times,order,batch,capacity,deadline):
    size=initial.shape[0]
    depth=np.zeros(size,np.int64)
    wasted=np.zeros(size,np.float64)
    for start in range(0,size,batch):
        stop=min(size,start+batch)
        queue=[(0.,0,0) for dummy in range(0)]
        for pos in range(start,stop):
            if initial[pos]>0:
                heappush(queue,(-np.float64(initial[pos]),np.int64(order[pos]),pos))
        left=capacity*(stop-start)
        while len(queue)>0 and left>0:
            priority,tie,pos=heappop(queue)
            level=depth[pos]
            cost=service_times[pos,level] if deadline else STEPS[level]
            if cost>left:
                if deadline:
                    wasted[pos]=cost
                    break
                continue
            left-=cost
            depth[pos]+=1
            if level==0 and second[pos]>0:
                heappush(queue,(-np.float64(second[pos]),tie,pos))
    return depth,wasted


def priorities(group,model,odds,other,variant,rng):
    if variant=='random':
        return rng.random((2,len(other)))
    if variant=='uncertainty':
        return 1/(1+np.nan_to_num(np.abs(odds[:,:2].T),nan=0.,posinf=100.))
    if variant=='conflict':
        return np.broadcast_to(1.+other,(2,len(other)))
    return np.stack([model[variant][stage,state(group,odds,other,stage)] for stage in (0,1)])
