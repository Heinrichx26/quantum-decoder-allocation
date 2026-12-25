from experiment import np
from numba import njit
from heapq import heappush, heappop


@njit
def deploy(dissent,alt,flip,charge,action,batch,budget,order):
    size=len(alt)
    draws=np.zeros(size,np.int16)
    known=np.full(size,2,np.int8)
    output=np.zeros(size,np.uint8)
    for start in range(0,size,batch):
        end=min(size,start+batch)
        queue=[(0.,0,0,0) for dummy in range(0)]
        for pos in range(start,end):
            heappush(queue,(-np.float64(charge[0,2,0]),0,np.int64(order[pos]),pos))
        for step in range(int(budget*(end-start))):
            if len(queue)==0:
                break
            priority,level,tie,pos=heappop(queue)
            count=draws[pos]
            state=known[pos]
            opposed=dissent[pos,count-1] if count else 0
            decision=action[count,state,opposed]
            if decision==0:
                continue
            if decision==2:
                state=int(alt[pos])
                known[pos]=state
            else:
                count+=1
                opposed=dissent[pos,count-1]
                draws[pos]=count
            if action[count,state,opposed]!=0:
                heappush(queue,(-np.float64(charge[count,state,opposed]),np.int64(count+int(state!=2)),tie,pos))
        for pos in range(start,end):
            count=draws[pos]
            opposed=dissent[pos,count-1] if count else 0
            output[pos]=flip[count,known[pos],opposed]
    return output,draws,known<2


def run(row,model,batch,budget,order):
    return deploy(row['dissent'],row['disagree'],model['flip'],model['charge'],model['dispatch'],batch,budget,order)


def dispatch(model):
    maximum=(model['action']>0).sum(axis=0)
    select=np.maximum(maximum-1,0)
    model['dispatch']=np.take_along_axis(model['action'],select[None,:,:,:],axis=0)[0]
    return model
