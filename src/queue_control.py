from experiment import np, config, sample_groups, cached, load
from numba import njit


ACTIONS=('fast','seed','pair','five','full','union')
POLICIES=(*ACTIONS,'greedy','no_load','plan','slack','guarded')
LEVELS=64
CLASSES=4


def classify(detectors,thresholds=None):
    if thresholds is None:
        thresholds=np.quantile(detectors,np.arange(1,CLASSES)/CLASSES)
    return np.searchsorted(thresholds,detectors).astype(np.int32),thresholds


def training(small):
    totals=np.zeros((3,CLASSES,5))
    sizes=np.zeros((3,CLASSES))
    for group in sample_groups('smoke' if small else 'familiar'):
        end=1200 if small else 30000
        bucket=(config(group)[1]-3)//2
        raw=load(group,'detectors')['detection_events'][:end]
        levels,_=classify(np.bitwise_count(raw).sum(axis=1))
        with np.load(cached('evidence',group)) as record:
            wrong=record['wrong'][:end].astype(bool)
        with np.load(cached('refine',group)) as mass:
            ratios=[mass[key][:end] for key in ('seed','alt_only')]
            for key,backup in [('joint','narrow'),('deep','wide')]:
                values=mass[key][:end]
                ratios.append(np.where(np.isnan(values),mass[backup][:end],values))
            estimates=np.column_stack([wrong]+[wrong^(values<0) for values in ratios])
        np.add.at(totals[bucket],levels,estimates)
        np.add.at(sizes[bucket],levels,1)
    assert sizes.sum()==(3600 if small else 840000)
    return totals/np.maximum(sizes[:,:,None],1),sizes


def costs(trace):
    primary=trace[:,1]
    final=np.column_stack([trace[:,0],primary+trace[:,2],primary+trace[:,3]+trace[:,4],
        primary+trace[:,3]+trace[:,5]+trace[:,6],primary+trace[:,3]+trace[:,5]+trace[:,7]+trace[:,8],
        primary+trace[:,3]+trace[:,5]+trace[:,7]+trace[:,9]])
    return np.ascontiguousarray(primary),final


def decisions(trace):
    base=trace[:,11].astype(np.int8)
    predicted=base[:,None]^(trace[:,[14,16,18,20,21]]<0)
    return np.column_stack([base,predicted]).astype(np.int8)


@njit
def transitions(base,times,levels,loss,period,deadline,batch):
    bins=LEVELS+1
    states=bins*batch
    options=5
    immediate=np.zeros((states,CLASSES,options))
    skipped=np.zeros_like(immediate)
    transfer=np.zeros((states,CLASSES,options,states))
    for state in range(states):
        phase=state//bins
        wait=deadline*(state%bins)/LEVELS
        increment=batch*period if phase==batch-1 else 0.
        next_phase=(phase+1)%batch
        for index in range(len(levels)):
            level=levels[index]
            for action in range(options):
                duration=times[index,action] if wait<deadline else 0.
                if wait>=deadline:
                    immediate[state,level,action]+=1.
                elif wait+duration<=deadline:
                    immediate[state,level,action]+=loss[level,action]
                elif action>0 and wait+base[index]<=deadline:
                    immediate[state,level,action]+=loss[level,0]
                else:
                    immediate[state,level,action]+=1.
                future=max(0.,wait+duration-increment)
                phase_id=next_phase
                if future>=deadline:
                    rounds=int((future-deadline)//(batch*period))+1
                    future=max(0.,future-rounds*batch*period)
                    skipped[state,level,action]+=rounds*batch-phase_id
                    phase_id=0
                loc=future*LEVELS/deadline
                left=min(int(loc),LEVELS-1)
                offset=phase_id*bins+left
                transfer[state,level,action,offset]+=1.-(loc-left)
                transfer[state,level,action,offset+1]+=loc-left
    return immediate/len(levels),skipped/len(levels),transfer/len(levels)


def plan(cal,loss,period,deadline,batch):
    levels,thresholds=classify(cal[:,12])
    immediate,skipped,kernel=transitions(*costs(cal),levels,loss,period,deadline,batch)
    assert np.allclose(kernel.sum(axis=-1).sum(axis=1),1.)
    greedy=immediate.argmin(axis=-1)
    policies=[greedy]
    errors=[]
    for condition in (False,True):
        stage=immediate if condition else immediate.sum(axis=1,keepdims=True)
        extra=skipped if condition else skipped.sum(axis=1,keepdims=True)
        trans=kernel if condition else kernel.sum(axis=1,keepdims=True)
        linear=trans.reshape(-1,trans.shape[-1])
        value=np.zeros(len(stage))
        price=0.
        for iteration in range(1500):
            expected=stage+(1.-price)*extra+(linear@value).reshape(stage.shape)
            improved=expected.min(axis=-1).sum(axis=1)
            delta=improved-value
            residual=np.max(np.abs(delta-price))
            if residual<1e-8:
                break
            price=0.5*(price+improved[0])
            value=0.5*(value+improved-improved[0])
        errors.append(residual)
        policies.append(np.broadcast_to(expected.argmin(axis=-1),greedy.shape))
    for quantile in (0.5,0.95):
        lookup=np.zeros_like(greedy)
        for level in range(CLASSES):
            mask=levels==level
            _,duration=costs(cal[mask] if mask.any() else cal)
            cutoff=np.quantile(duration[:,:5],quantile,axis=0)
            waiting=np.arange(len(greedy))%(LEVELS+1)*deadline/LEVELS
            room=(batch-np.arange(len(greedy))//(LEVELS+1))*period-waiting
            room=np.minimum(deadline-waiting,room/(batch-np.arange(len(greedy))//(LEVELS+1)))
            lookup[:,level]=np.where(room[:,None]>=cutoff[None,:],np.arange(5),0).max(axis=1)
        policies.append(lookup)
    return thresholds,np.ascontiguousarray(np.stack(policies),np.int32),np.array(errors)


@njit
def serve(base,times,levels,table,period,deadline,batch,policy):
    clock=0.
    log=np.empty((len(levels),6))
    for index in range(len(levels)):
        arrival=(index-index%batch)*period
        start=max(clock,arrival)
        wait=start-arrival
        if wait>=deadline:
            log[index]=np.array([-1.,-1.,wait,0.,deadline,0.])
            continue
        loc=int(wait*LEVELS/deadline+0.5)
        state=index%batch*(LEVELS+1)+loc
        action=policy if policy<6 else table[policy-6,state,levels[index]]
        duration=times[index,action]
        clock=start+duration
        release=wait+duration
        waste=0.
        chosen=action
        if release>deadline:
            if action!=0 and wait+base[index]<=deadline:
                chosen=0
                release=wait+base[index]
                waste=duration-base[index]
            else:
                chosen=-1
                release=deadline
                waste=duration
        log[index]=np.array([float(action),float(chosen),wait,duration,release,waste])
    return log
