"""Independent logical target for the bounded-wait feedback experiment."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pymatching
from scipy.stats import beta
import stim


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'feedback' / 'stall_simulation'
NOISE = 0.001
DISTANCES = (3, 5, 7)
BASE_ROUNDS = 63
MAX_WAIT = 64
BATCH = 2048


def memory(distance, rounds, noise):
    return stim.Circuit.generated(
        'surface_code:rotated_memory_z', distance=distance, rounds=rounds,
        after_clifford_depolarization=noise,
        before_round_data_depolarization=noise,
        after_reset_flip_probability=noise,
        before_measure_flip_probability=noise,
    )


def check_conditional_flip(distance):
    # The leftmost data column crosses the top logical Z string once.
    circuit = memory(distance, BASE_ROUNDS, 0)
    coords = circuit.get_final_qubit_coordinates()
    measurement = next(i for i, op in enumerate(circuit) if op.name == 'M')
    qubits = [t.value for t in circuit[measurement].targets_copy() if coords[t.value][0] == 1]
    if len(qubits) != distance:
        raise ValueError('Unexpected logical support')
    changed = circuit[:measurement]
    changed.append('X', qubits)
    changed += circuit[measurement:]
    converter = circuit.compile_m2d_converter()
    for instruction, expected in ((circuit, 0), (changed, 1)):
        raw = instruction.compile_sampler(seed=100 + distance).sample(shots=32)
        detectors, logical = converter.convert(measurements=raw, separate_observables=True)
        if detectors.any() or not np.all(logical == expected):
            raise ValueError('Incorrect logical X action')


def evaluate(setting):
    distance, wait, shots, seed = setting
    circuit = memory(distance, BASE_ROUNDS + wait, NOISE)
    model = circuit.detector_error_model(decompose_errors=True)
    decoder = pymatching.Matching.from_detector_error_model(model)
    sampler = circuit.compile_detector_sampler(seed=seed)
    failures = 0
    for start in range(0, shots, BATCH):
        detectors, truth = sampler.sample(shots=min(BATCH, shots - start),
                                          separate_observables=True, bit_packed=True)
        bits = decoder.decode_batch(detectors, bit_packed_shots=True)
        if bits.shape != truth.shape or bits.shape[1] != 1:
            raise ValueError('Expected one logical bit')
        failures += np.count_nonzero(bits != truth)
    # Simultaneous exact binomial intervals over all distances and wait lengths.
    tail = .025 / (len(DISTANCES) * (MAX_WAIT + 1))
    lower = beta.ppf(tail, failures, shots - failures + 1) if failures else 0.
    upper = beta.isf(tail, failures + 1, shots - failures) if failures < shots else 1.
    return dict(distance=distance, wait=wait, rounds=BASE_ROUNDS + wait, noise=NOISE,
                seed=seed, shots=shots, failures=failures, risk=failures / shots,
                lower=lower, upper=upper, stim=stim.__version__, pymatching=pymatching.__version__)


def run(phase, shots, workers):
    smoke = phase == 'smoke'
    if smoke:
        shots = 6000
    if min(workers, shots) <= 0:
        raise ValueError('Positive shot count and process count required')
    for distance in DISTANCES:
        check_conditional_flip(distance)
    waits = [0, MAX_WAIT] if smoke else range(MAX_WAIT + 1)
    seed = 291740 if smoke else 435800
    settings = [(d, wait, shots, seed + 1000 * d + wait) for wait in waits for d in DISTANCES]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(evaluate, settings):
            records.append(record)
            if len(records) % 30 == 0:
                print(f'Completed {len(records)} of {len(settings)} target circuits', flush=True)
    frame = pd.DataFrame(records)
    if not ((frame.lower <= frame.risk) & (frame.risk <= frame.upper)).all():
        raise ValueError('Invalid binomial interval')
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / f'target_{phase}.csv', index=False)
    print(frame[frame.wait.isin([0, MAX_WAIT])].to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'series'])
    parser.add_argument('--shots', type=int, default=20_000)
    parser.add_argument('--workers', type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()
    run(args.phase, args.shots, args.workers)
