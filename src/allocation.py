from experiment import np
from posterior import Beliefs


PRICES=np.r_[0.,np.geomspace(1e-7,0.1,112)]


def solve(belief,prices=PRICES,variant='adaptive',relative=1.):
    members=belief.members
    price=prices[:,None,None]
    shape=(members+1,3,members+1)
    flip=np.zeros(shape,np.uint8)
    charge=np.zeros(shape,np.float32)
    action=np.zeros((len(prices),*shape),np.uint8)
    work=np.empty(0)
    for draws in range(members,-1,-1):
        risk=belief.risk[draws][None,:,:]
        stop=np.broadcast_to(risk,(len(prices),3,draws+1)).copy()
        best=stop.copy()
        flip[draws,:,:draws+1]=belief.flip[draws]
        choose=action[:,draws,:,:draws+1]
        if draws<members:
            prob=belief.dissent[draws][None,:,:]
            future=work if variant!='myopic' else belief.risk[draws+1][None,:,:]
            probe=price+future[:,:,:-1]*(1-prob)+future[:,:,1:]*prob
            choose[probe<best-1e-12]=1
            best=np.minimum(best,probe)
        if variant!='no_alternate':
            prob=belief.disagreement[draws]
            after=best if variant!='myopic' else stop
            alternate=relative*prices[:,None]+after[:,0]*(1-prob)+after[:,1]*prob
            choose[:,2][alternate<best[:,2]-1e-12]=2
            best[:,2]=np.minimum(best[:,2],alternate)
        assert np.all(np.diff((choose>0).astype(np.int8),axis=0)<=0)
        charge[draws,:,:draws+1]=np.where(choose>0,price,0).max(axis=0)
        work=best
    return {'price':prices,'flip':flip,'charge':charge,'action':action,'value':work[:,2,0]}


def tables(prior,variant='adaptive',relative=1.):
    beliefs=Beliefs(prior,goal='majority' if variant=='majority' else 'actual')
    return solve(beliefs,variant=variant,relative=relative)
