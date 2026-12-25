from experiment import run, save_npz, load, np, cached, read_cache
from harmony import stim, decode, parameters, graph


def measure(group,smoke):
    path=cached('smoke/alt_score' if smoke else 'alt_score',group)
    if path.exists() and not smoke:
        return group+' cached'
    raw=load(group,'detectors')
    events=np.unpackbits(raw['detection_events'][:500 if smoke else None],axis=1,bitorder='little')
    dem=stim.DetectorErrorModel(raw['second_dem'].tobytes().decode())
    base=stim.DetectorErrorModel(raw['base_dem'].tobytes().decode())
    first,extra=graph(base,with_scores=True)
    other=graph(dem)
    for index in (0,1,2,4,5):
        assert np.array_equal(first[index],other[index])
    pred,elapsed,score=decode(parameters(other,0),events,extra)
    reference=load(group)['second'][:len(events)]
    diff=np.count_nonzero(reference!=pred)
    assert diff<=len(events)*0.01
    original='smoke/alternate' if smoke else 'alternate'
    if cached(original,group).exists():
        assert np.array_equal(read_cache(original,group)['second'][:len(events)],pred)
    else:
        direct,cost=decode(parameters(other,0),events)
        assert np.array_equal(pred,direct)
        save_npz(cached('smoke/alternate' if smoke else 'alternate',group),{'second':direct,'us':cost})
    save_npz(path,{'second':pred,'us':elapsed,'nll':score})
    return group+' '+str(diff)


if __name__=='__main__':
    run(measure)
