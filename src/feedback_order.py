from argparse import ArgumentParser
import ctypes
import numpy as np
import pandas as pd

from experiment import config, load
from feedback_other import groups
from feedback_walk_run import HOME, SOURCE, inputs
from series_data import cases
from stream_trace import prepare
from ticket_run import design


ENGINE = ctypes.CDLL(str(SOURCE/'vendor'/'feedback_order.dll')).inspect_order
ENGINE.argtypes = [ctypes.c_int]*5 + [ctypes.c_void_p]*11


def profile(collection, name, phase):
    start, amount = {'smoke':(12500,120), 'pilot':(30000,5000), 'series':(27500,2500)}[phase]
    if collection < 3:
        shape,arrays,owners,packed,truth,shots = inputs(collection,name,start,amount)
        raw = packed[64:]
        distance = 5
    else:
        start,amount = {'smoke':(12500,120), 'pilot':(10000,5000), 'series':(42000,3000)}[phase]
        packed,shape,arrays,owners = prepare(name,1)
        raw = packed[start:start+amount]
        truth = load(name)['truth'][start:start+amount]
        distance = config(name)[1]
    assert len(raw)==len(truth)==amount and raw.flags.c_contiguous
    output = np.full((amount,15),np.nan)
    status = ENGINE(*shape,amount,raw.shape[1],*[item.ctypes.data for item in [*arrays,raw,output]])
    if status or not np.isfinite(output).all():
        raise ValueError(name)
    assert np.isin(output[:,[0,1,2,7,8,9,11]],[0,1]).all()
    assert (output[:,[10,13]]<=output[:,14:]).all()
    first,second,final,logical,auxiliary,state,confidence,exit_first,raw_pair,ratio,visits,stable,initial,visits_exit,cap = output.T
    assert ((second==final)|(state>=3)).all()
    changed = first!=second
    close = confidence < .3
    small = np.maximum(logical,auxiliary)<12
    admitted = state>=8
    retain = (~changed)&close&admitted
    guarded = np.where(retain,final,second)
    data = pd.DataFrame(dict(collection=collection,distance=distance,group=name,start=start,shots=1,
        exit_first=exit_first!=truth,raw_pair=raw_pair!=truth,ratio=ratio!=truth,ranked=first!=truth,
        revised=second!=truth,reviewed=final!=truth,changed=changed,small=small,close=close,
        requested=admitted,retained=retain,guarded=guarded!=truth,
        repaired=(second!=truth)&(final==truth),reversed=(second==truth)&(final!=truth),
        visits=visits,visits_exit=visits_exit,capped=(visits==cap)&(cap>0),certified=stable))
    return data.groupby(['collection','distance','group','start','changed','small','close'],as_index=False).sum()


def run(phase):
    jobs = [(1,name) for name in cases(phase)]
    if phase!='pilot':
        jobs.extend((2,name) for name in groups(phase))
    jobs.extend((3,name) for name in design('held' if phase=='series' else phase))
    table = pd.concat([profile(collection,name,phase) for collection,name in jobs],ignore_index=True)
    assert (table.revised-table.reviewed==table.repaired-table.reversed).all()
    folder = HOME/'dual_check'
    folder.mkdir(parents=True,exist_ok=True)
    table.to_csv(folder/('order_'+phase+'.csv'),index=False)
    print(table.groupby(['collection','distance'])[['shots','exit_first','raw_pair','ratio','ranked','revised','reviewed',
                                               'capped','requested','retained','guarded']].sum().to_string())
    print(table.groupby(['changed','small','close'])[['requested','repaired','reversed']].sum().to_string())


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot','series'])
    if not __debug__:
        raise RuntimeError('Enable checks')
    run(parser.parse_args().phase)
