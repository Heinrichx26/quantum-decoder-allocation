from experiment import np
from queue_control import costs, LEVELS, CLASSES, classify
from numba import njit


OPTIONS=('protected','no_reserve','no_checkpoint','static_guard','no_queue')


def envelope(fast,period,batch):
    if len(fast)%batch:
        raise ValueError('incomplete batch')
    cumulative=0.
    required=np.zeros(len(fast))
    for pos in range(len(fast)-1,0,-1):
        advance=period*batch if pos%batch==0 else 0.
        cumulative=max(0.,fast[pos]-advance+cumulative)
        required[pos-1]=cumulative
    return np.quantile(required.reshape(-1,batch),.99,axis=0,method='higher')


def calibration(cal,period,deadline,batch):
    primary,times=costs(cal)
    reserves=envelope(times[:,0],period,batch)
    categories,thresholds=classify(cal[:,12])
    forecast=np.empty((CLASSES,4))
    for state in range(CLASSES):
        valid=categories==state
        if not valid.any():
            valid[:]=True
        ratios=(times[valid,1:5]-primary[valid,None])/np.maximum(primary[valid,None],.1)
        forecast[state]=np.quantile(ratios,.5,axis=0)
    return reserves,thresholds,forecast


@njit
def protect(primary,times,levels,lookup,period,deadline,batch,reserve,forecast,variant):
    clock=0.
    log=np.empty((len(levels),6))
    for index in range(len(levels)):
        phase=index%batch
        arrival=(index-phase)*period
        start=max(clock,arrival)
        wait=start-arrival
        if wait>=deadline:
            log[index]=np.array([-1.,-1.,wait,0.,deadline,0.])
            continue
        state=phase*(LEVELS+1)+int(wait*LEVELS/deadline+0.5)
        level=levels[index]
        action=lookup[1,state,level] if variant!=4 else 4
        room=deadline-wait-(reserve[phase] if variant!=1 else 0.)
        if variant==3 and room<=period:
            action=0
        duration=times[index,0]
        if action>0:
            elapsed=primary[index]
            if variant!=2:
                while action>0 and elapsed*(1+forecast[level,action-1])>room:
                    action-=1
            duration=times[index,action] if action>0 else elapsed
        clock=start+duration
        release=wait+duration
        waste=0.
        chosen=action
        if release>deadline:
            if action!=0 and wait+primary[index]<=deadline:
                chosen=0
                release=wait+primary[index]
                waste=duration-primary[index]
            else:
                chosen=-1
                release=deadline
                waste=duration
        log[index]=np.array([float(action),float(chosen),wait,duration,release,waste])
    return log
