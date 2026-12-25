"""Recover paired decoder and controller clocks from the Zenodo feedback experiment."""
from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def summarize(data, smoke):
    reference = pd.read_csv(data / 'fig4b_decoding_response_time.csv').set_index('rounds')
    rows = []
    with h5py.File(data / 'fast_feedback_raw_data.h5', 'r') as archive:
        for rounds in ([9] if smoke else range(2, 10)):
            result = archive[f'circuit_{rounds-2}/result']
            counters = result['decoder_shot_results']
            names = list(counters.attrs['decoder_registers'][2:5])
            if names != [f'MGUEVCNTR_{i}' for i in range(3)] or result.attrs['rounds'] != rounds:
                raise ValueError('Unexpected timing record')
            # Zenodo record 15364358 assigns value 1 to the conditional flip.
            command = counters[:, 0]
            target = str(result.attrs['conditional_qubit'])
            readings = result['hard_measurements'][target][:]
            if not np.isin(command, [0, 1, 2]).all() or readings.shape != (1000, rounds + 1):
                raise ValueError('Unexpected command register or readout count')
            before, after = readings[:, -2:].T
            if not np.isin(readings, [0, 1]).all():
                raise ValueError('Expected binary readouts')
            branch = {}
            for initial in (0, 1):
                for flip in (0, 1):
                    mask = (before == initial) & ((command == 1) == flip)
                    key = f'initial{initial}_flip{flip}'
                    branch[key] = int(mask.sum())
                    branch[key + '_changed'] = int((mask & (before != after)).sum())
            decode = 6.4 * counters[:, 2:5].sum(axis=1)
            elapsed = 4.0 * result['time'][:] + 1580.0
            if len(decode) != 1000 or np.any(elapsed < decode):
                raise ValueError('Inconsistent clock order or trial count')
            overhead = (elapsed - decode) / 1000.0
            row = reference.loc[rounds]
            np.testing.assert_allclose([decode.mean(), elapsed.mean()],
                                       [row.decoding_time, row.control_system_logic], rtol=0, atol=1e-7)
            for cutoff in ([11] if smoke else [5,8,10,11,12,15,20]):
                late = decode > cutoff * 1000
                missing = elapsed > cutoff * 1000
                rows.append(dict(rounds=rounds, cutoff=cutoff, trials=len(late),
                                 overhead_min_us=overhead.min(), overhead_median_us=np.median(overhead),
                                 overhead_p95_us=np.quantile(overhead, .95), overhead_max_us=overhead.max(),
                                 decode_late=int(late.sum()), controller_late=int(missing.sum()),
                                 extra=int((missing & ~late).sum()), **branch))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'ankaa')
    args = parser.parse_args()
    result = summarize(args.data, args.phase == 'smoke')
    folder = ROOT / 'results' / 'feedback' / ('load_comparison_smoke' if args.phase=='smoke' else 'load_comparison')
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / 'clocks.csv', index=False)
    print(result[result.rounds==9].to_string(index=False))
