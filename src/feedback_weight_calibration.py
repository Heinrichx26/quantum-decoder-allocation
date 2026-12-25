from argparse import ArgumentParser

import numpy as np
import pandas as pd

from feedback_policy import HOME
from feedback_post_test import probe, inputs, patch_inputs, design, cases


def run(phase):
    small = phase=='smoke'
    options = [(96,.005,.08,1,256,.001),(128,.005,.04,1,384,.0005),(192,.003,.02,1,512,.0001),
               (192,.003,.02,1,384,.001),(192,.003,.10,1,384,.001),(96,.005,.16,1,160,.002)]
    selected = [(5,group) for group in cases(phase)]
    selected.extend((7,group) for group in design(phase) if group.startswith('d7'))
    rows = []
    for distance,group in selected:
        batch = inputs(1,group,24000,300 if small else 5000) if distance==5 else patch_inputs(group,'smoke')
        for gain in ([.85] if small else [.65,.85,1.,1.3,1.65]):
            output = probe(batch,options,gain,0.)
            for index in range(len(options)):
                part = output[:,index]
                rows.append(dict(distance=distance,group=group,gain=gain,variant=index,error=np.mean(part[:,0]!=batch[4]),
                                 mean=part[:,1:4].sum(axis=1).mean(),prior=part[:,1].mean(),project=part[:,2].mean(),
                                 logical=part[:,3].mean(),resolved=part[:,7].mean()))
    frame = pd.DataFrame(rows)
    print(frame.groupby(['distance','variant','gain']).error.mean().unstack().round(5))
    print(frame.groupby(['distance','variant'])[['mean','prior','project','logical','resolved']].mean().round(3))
    frame.to_csv(HOME/'dual_check'/('weight_'+phase+'.csv'),index=False)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['smoke','pilot'])
    run(parser.parse_args().phase)
