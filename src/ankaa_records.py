from argparse import ArgumentParser
from collections import Counter
from ast import literal_eval
from ankaa_data import acquire, ROOT
from pathlib import Path
import numpy as np
import h5py
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).parent/'vendor'))
import stim


def recover(archive,rounds,table):
    group=archive['circuit_'+str(rounds-2)]
    result=group['result']
    assert result.attrs['rounds']==rounds and not result.attrs['use_resets']
    circuit=stim.Circuit(group['stim_circuits/stim_circuit_0'][()].decode())
    coordinates=circuit.get_final_qubit_coordinates()
    mapping={tuple(row[:2]):row[2] for row in group['qubit_mapping'][:]}
    physical={index:mapping[tuple(value)] for index,value in coordinates.items()}
    sequence=literal_eval(result.attrs['measured_qubits'])
    history=[]
    used=Counter()
    ordered=[]
    for operation in circuit.flattened():
        if operation.name=='M':
            nodes=[physical[item.value] for item in operation.targets_copy()]
            for node in nodes:
                history.append(result['hard_measurements'][str(node)][:,used[node]])
                used[node]+=1
            ordered.append(nodes)
    assert ordered==sequence and len(ordered)==rounds
    for node,count in used.items():
        assert result['hard_measurements'][str(node)].shape==(1000,count+(node==result.attrs['conditional_qubit']))
    measured=np.column_stack(history).astype(bool)
    syndrome,truth=circuit.compile_m2d_converter().convert(measurements=measured,separate_observables=True)
    assert truth.shape==(1000,1) and syndrome.shape==(1000,4*(rounds-1))
    assert np.array_equal(truth[:,0],np.logical_xor.reduce(measured[:,:4],axis=1))
    register=result['decoder_shot_results']
    assert list(register.attrs['decoder_registers'][:5])==['DASR','DSR','MGUEVCNTR_0','MGUEVCNTR_1','MGUEVCNTR_2']
    assert np.isin(register[:,0],[0,1,2]).all()
    corrected=register[:,0]==1
    decode_ns=6.4*register[:,2:5].sum(axis=1)
    elapsed_ns=4*result['time'][:]+1580
    summary=table.loc[rounds]
    assert np.allclose([decode_ns.mean(),decode_ns.std(),elapsed_ns.mean(),elapsed_ns.std()],
        [summary.decoding_time,summary.decoding_time_std,summary.control_system_logic,summary.control_system_logic_std],rtol=0,atol=1e-7)
    assert np.all(elapsed_ns>=decode_ns)
    return dict(rounds=rounds,syndrome=syndrome,truth=truth[:,0],corrected=corrected,decode_ns=decode_ns,
        elapsed_ns=elapsed_ns,raw=measured[:,:4*rounds],packed=register[:,7:].astype(np.uint32))


def replay(stage):
    summary=pd.read_csv(acquire('fig4b_decoding_response_time.csv')).set_index('rounds')
    save=ROOT/stage
    save.mkdir(parents=True,exist_ok=True)
    with h5py.File(acquire('fast_feedback_raw_data.h5'),'r') as archive:
        for rounds in ([2,9] if stage=='smoke' else range(2,10)):
            row=recover(archive,rounds,summary)
            failed=row['truth']!=row['corrected']
            print(rounds,len(failed),failed.sum(),row['elapsed_ns'].mean(),row['decode_ns'].mean(),
                  np.round([row['elapsed_ns'][mask].mean() for mask in [failed,~failed]],2))
            np.savez_compressed(save/f'record{rounds}.npz',**row)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','full'])
    replay(parser.parse_args().stage)
