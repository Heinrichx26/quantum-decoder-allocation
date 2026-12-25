from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from experiment import RESULTS, np, cached, save_npz
from series_data import cases, location
from series_run import prepare
import ctypes
import pandas as pd


LIBRARY=Path(__file__).parent/'vendor'/'region_check.dll'
CHECK=ctypes.CDLL(str(LIBRARY)).check_regions
CHECK.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*11


def run(group,stage):
    with np.load(location(group)) as raw,np.load(cached('capacity/'+stage+'/workers2',group)) as measured:
        shots=measured['shots']
        truth=raw['truth'][shots]
        size,arrays,owners=prepare(raw)
        packed=np.ascontiguousarray(raw['detection_events'][shots])
        completed=measured['trace'][measured['order']==5]
        selected=measured['trace'][measured['order']==2]
    report=np.full((len(shots),9),np.nan)
    status=CHECK(*size,len(shots),packed.shape[1],*[item.ctypes.data for item in [*arrays,packed,report]])
    if status:
        raise RuntimeError((group,status))
    plain,correlated,refined,connected,odds,columns,rank,width,cells=report.T
    assert np.all(completed[:,:,8:11]==report[:,:3])
    assert np.array_equal(connected==0,completed[0,:,4]==2)
    assert np.array_equal(np.isnan(odds),completed[0,:,4]==3)
    assert np.all((selected[:,:,10]<0)|(selected[:,:,10]==refined))
    assert np.all((columns>=rank)&(rank>=0))
    assert np.all((plain==correlated)|(connected==1))
    assert np.all((refined==correlated)|(connected==1))
    assert np.all(cells[~np.isnan(odds)]<=65536)
    assert np.all((refined==correlated)|np.isfinite(odds))
    events=selected[:,:,10]>=0
    reached=events&(selected[:,:,7]<=63)
    prior=np.where(selected[:,:,9]>=0,selected[:,:,9],selected[:,:,8])
    change=(prior!=truth).astype(int)-(refined!=truth).astype(int)
    filename=cached('regions/'+stage,group)
    save_npz(filename,dict(shots=shots,truth=truth,report=report))
    rows=[]
    for label,mask in [('disconnected',connected==0),('agree',(connected==1)&(plain==correlated)),('differ',plain!=correlated)]:
        take=mask&np.isfinite(odds)
        difference=(correlated[mask]!=truth[mask]).astype(int)-(refined[mask]!=truth[mask]).astype(int)
        rows.append(dict(group=group,sample=int(group.split('/')[0].split('_')[-1]),basis=group.split('/')[2],
            case=label,shots=mask.sum(),capped=np.isnan(odds[mask]).sum(),exact=take.sum(),
            rescue=(difference==1).sum(),spoil=(difference==-1).sum(),net=difference.sum(),
            flip=(refined[mask]!=correlated[mask]).sum(),prefix_errors=(correlated[mask]!=truth[mask]).sum(),
            full_errors=(refined[mask]!=truth[mask]).sum(),dispatched=(events&mask).sum(),arrived=(reached&mask).sum(),
            net63=change[reached&mask].sum(),min_margin=np.abs(odds[take]).min(initial=np.inf),
            digest=sha256(filename.read_bytes()).hexdigest(),binary=sha256(LIBRARY.read_bytes()).hexdigest()))
    return rows


def main(stage):
    frame=pd.DataFrame([row for group in cases(stage) for row in run(group,stage)])
    frame.to_csv(RESULTS/'regions'/stage/'checks.csv',index=False)
    assert np.array_equal(frame.net,frame.rescue-frame.spoil)
    print(frame.groupby('case')[['shots','capped','exact','flip','rescue','spoil','net','prefix_errors','full_errors','dispatched','arrived','net63']].sum().to_string())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    main(parser.parse_args().stage)
