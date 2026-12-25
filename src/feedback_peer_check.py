from argparse import ArgumentParser
import ctypes

import numpy as np
import pandas as pd

from experiment import config, load, read_cache
from feedback_walk_run import SOURCE
from feedback_stats import HOME
from stream_trace import prepare
from ticket_run import design


def evaluate(group,small):
    paired = read_cache('paired',group)
    hyper = read_cache('hamld/sample',group)
    records = load(group)
    matching = read_cache('matching',group)
    packed,shape,arrays,owners = prepare(group,1)
    shots = paired['indices'][:32 if small else 2000]
    assert np.array_equal(shots,np.arange(40000,40000+len(shots)))
    truth = records['truth'][shots]
    raw = np.ascontiguousarray(packed[shots])
    engine = ctypes.CDLL(str(SOURCE/'vendor'/'feedback_peer.dll')).peer
    engine.argtypes = [ctypes.c_int]*5+[ctypes.c_void_p]*11
    replies = np.full((len(truth),4),-1,np.int32)
    status = engine(*shape,len(truth),raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,replies]])
    assert status==0 and np.isin(replies[:,:3],[0,1]).all()
    prediction = replies[:,2]
    fallback = matching['corr'][shots]
    for method in ['forest','gari','lsd','relay','hamld','corr','harmony','libra']:
        if method=='hamld':
            amount = min(len(hyper['indices']),len(shots))
            assert np.array_equal(shots[:amount],hyper['indices'][:amount])
            answer = hyper['answers'][:amount]
            valid = hyper['valid'][:amount]
        elif method in ['corr','harmony','libra']:
            amount = len(shots)
            answer = fallback if method=='corr' else records[method][shots]
            valid = np.ones(amount,bool)
        else:
            amount = len(shots)
            answer = paired[method][:amount]
            valid = paired[method+'_ok'][:amount]
        assert valid.dtype==bool and answer.shape==valid.shape==(amount,)
        assert np.isin(answer[valid],[0,1]).all()
        failed = np.where(valid,answer,fallback[:amount])!=truth[:amount]
        proposed = prediction[:amount]!=truth[:amount]
        yield dict(group=group,distance=config(group)[1],method=method,shots=amount,unresolved=(~valid).sum(),
                   first=(replies[:amount,0]!=truth[:amount]).sum(),second=(replies[:amount,1]!=truth[:amount]).sum(),
                   review=(replies[:amount,3]>=8).sum(),
                   valid_reference=(valid&failed).sum(),valid_proposed=(valid&proposed).sum(),reference=failed.sum(),
                   proposed=proposed.sum(),repairs=(failed&~proposed).sum(),reversals=(~failed&proposed).sum())


def collect(phase):
    small = phase=='smoke'
    jobs = design('smoke' if small else 'held')
    frame = pd.DataFrame([row for group in jobs for row in evaluate(group,small)])
    assert (frame.reference-frame.proposed==frame.repairs-frame.reversals).all()
    frame.to_csv(HOME/('weighted_'+phase)/'peer_checks.csv',index=False)
    print(frame.groupby('method').sum(numeric_only=True).drop(columns='distance').to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','series'])
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    collect(parser.parse_args().phase)
