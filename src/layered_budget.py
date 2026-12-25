from experiment import np
from scipy.optimize import linprog
from scipy.sparse import kron, eye
from numba import njit


def stages(record):
    native=record['output']
    raw=record['elapsed']
    active=np.isfinite(raw)
    times=np.where(active,raw,native[:,10,None])
    times[~active[:,4],3]=native[~active[:,4],10]
    times[:,-1]=native[:,10]
    score=np.where(active,record['scores'],np.inf)
    improved=score[:,1:]<np.minimum.accumulate(score,axis=1)[:,:-1]
    selected=np.maximum.accumulate(np.column_stack([np.zeros(len(raw),int),improved*np.arange(1,100)]),axis=1)
    labels=np.take_along_axis(record['votes'],selected,axis=1)
    assert np.all(np.diff(times,axis=1)>=0) and np.array_equal(labels[:,-1],native[:,9])
    options={'fast':(native[:,[7]],native[:,[6]]),'five':(native[:,[0,2]],native[:,[8,1]]),
             'full':(native[:,[3,5]],native[:,[8,4]])}
    for count in (4,17,51,100):
        options['layer'+str(count)]=(times[:,:count],labels[:,:count])
    return options


def columns(record,options):
    start=int(record['calibration'])
    time,answer=options['layer100']
    quick,prediction=options['fast']
    service=np.column_stack([quick,time[:,3:]])[start:]
    decisions=np.column_stack([prediction,answer[:,3:]])[start:]
    return service.sum(axis=0)*1e-6,(decisions!=record['truth'][start:,None]).sum(axis=0)


def allocate(work,errors,budget):
    groups,actions=errors.shape
    equalities=kron(eye(groups),np.ones((1,actions)),format='csr')
    solution=linprog(errors.ravel(),A_ub=work.reshape(1,-1),b_ub=[budget],A_eq=equalities,
                     b_eq=np.ones(groups),method='highs')
    if not solution.success:
        raise ArithmeticError(solution.message)
    allocation=solution.x.reshape(groups,actions)
    price=-solution.ineqlin.marginals[0]
    lower=np.min(errors+price*work,axis=1).sum()-price*budget
    assert np.allclose(allocation.sum(axis=1),1.) and np.all(allocation>=-1e-8)
    assert np.isclose(solution.fun,lower,rtol=1e-10,atol=1e-7)
    assert (allocation*work).sum()<=budget+1e-7
    return dict(expected_errors=solution.fun,dual_bound=lower,used_sec=(allocation*work).sum(),
                price=price,mixing=(np.sum(allocation>1e-7,axis=1)>1).sum()),allocation


def forecast(times,calibration):
    durations=np.diff(times[:calibration],axis=1,prepend=0.)
    return np.array([np.median(stage[stage>0]) if np.any(stage>0) else 0. for stage in durations.T])


@njit
def fifo(times,labels,forecast_us,deadline,period,guard):
    clock=0.
    count,depth=times.shape
    records=np.zeros((count,4))
    for index in range(count):
        arrival=index*period
        wait=max(0.,clock-arrival)
        records[index,0]=-1
        records[index,2]=wait
        if wait>=deadline:
            continue
        spent=0.
        for stage in range(depth):
            if stage and guard and spent+forecast_us[stage]>deadline-wait:
                break
            spent=times[index,stage]
            if spent>deadline-wait:
                break
            records[index,0]=labels[index,stage]
            records[index,3]=spent+wait
        records[index,1]=spent
        clock=arrival+wait+spent
    return records


def checks():
    work=np.array([[1.,3.],[1.,5.]])
    errors=np.array([[3.,1.],[4.,3.]])
    result,shares=allocate(work,errors,5.)
    assert np.isclose(result['expected_errors'],4.75) and np.allclose(shares,[[0.,1.],[.75,.25]])
    test=np.array([[1.,19.],[1.,3.],[2.,4.],[2.,3.]])
    answers=np.array([[0.,1.],[1.,1.],[0.,0.],[1.,0.]])
    log=fifo(test,answers,np.array([1.,3.]),8.,5.,False)
    assert np.array_equal(log[:,0],[0.,-1.,-1.,0.])
    assert np.array_equal(log[:,2],[0.,14.,9.,4.])
    assert np.array_equal(log[:,1],[19.,0.,0.,3.])
