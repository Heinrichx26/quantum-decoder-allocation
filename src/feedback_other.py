from argparse import ArgumentParser
from hashlib import sha256
import json
from zipfile import ZipFile
import zlib

from archive72 import Directory, ROOT
from experiment import np, save_npz
from series_run import prepare, stim
from series_data import location


ARCHIVE = ROOT / 'set2'


def other(group):
    return ARCHIVE / 'shots' / (group.replace('/', '-')+'.npz')


def groups(stage):
    ids = [0] if stage == 'smoke' else range(1,35)
    return [f'sample_{index:02d}/d5_at_q5_5/{basis}/r10' for index in ids for basis in ('X','Z')]


def fetch(source, archive, group):
    path = other(group)
    if path.exists():
        return path
    prefix = source.name+'/'+group+'/'
    required = {'truth':'obs_flips_actual.b8', 'detection_events':'detection_events.b8',
                'metadata':'metadata.json', 'circuit':'circuit_ideal.stim',
                'measurements':'measurements.b8', 'sweep':'sweep_bits.b8',
                'base_dem':'decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem'}
    entries = {key:archive.getinfo(prefix+suffix) for key,suffix in required.items()}
    lower = min(item.header_offset for item in entries.values())
    upper = max(item.header_offset+item.compress_size+512 for item in entries.values())
    block = source.fetch(lower, upper)
    data = {}
    for key, item in entries.items():
        head = item.header_offset - lower
        lengths = np.frombuffer(block, dtype='<u2', count=2, offset=head+26)
        assert block[head:head+4]==b'PK\x03\x04' and item.compress_type in (0,8)
        assert block[head+30:head+30+int(lengths[0])].decode()==item.filename
        begin = head+30+int(lengths.sum())
        payload = block[begin:begin+item.compress_size]
        raw = zlib.decompress(payload,-15) if item.compress_type else payload
        assert len(raw)==item.file_size and zlib.crc32(raw)==item.CRC
        data[key] = np.frombuffer(raw, np.uint8)
    metadata = json.loads(data['metadata'].tobytes())
    total = metadata['shots']
    assert metadata['rounds']==10 and metadata['distance']==5 and total>=10064
    circuit = stim.Circuit(data['circuit'].tobytes().decode())
    def unpack(key, count):
        return np.unpackbits(data[key].reshape(total,-1),axis=1,bitorder='little',count=count).astype(bool)
    detections, truth = circuit.compile_m2d_converter().convert(
        measurements=unpack('measurements',circuit.num_measurements),
        sweep_bits=unpack('sweep',circuit.num_sweep_bits),separate_observables=True)
    data['detection_events'] = data['detection_events'].reshape(total,-1)
    assert np.array_equal(truth[:,0], data['truth'])
    assert np.array_equal(np.packbits(detections,axis=1,bitorder='little'),data['detection_events'])
    data['second_dem'] = data['base_dem']
    save_npz(path, data)
    return path


def declarations(raw, turns=0):
    circuit = stim.Circuit(raw.tobytes().decode())
    coordinates = circuit.get_final_qubit_coordinates()
    for step in range(turns):
        coordinates = {key:[point[1],10-point[0]] for key,point in coordinates.items()}
    result = []
    for inst in circuit.flattened():
        if inst.name == 'DETECTOR':
            result.append((inst.name, inst.targets_copy()))
        elif inst.name == 'OBSERVABLE_INCLUDE':
            result.append(str(inst))
        elif inst.num_measurements:
            assert inst.name in ('M', 'MR', 'MX')
            result.append((inst.name, [(coordinates[target.value], target.is_inverted_result_target)
                                       for target in inst.targets_copy()]))
    return result


def acquire(stage):
    source = Directory(2)
    digests = set()
    for filename in sorted(location('unused').parent.glob('*.npz')):
        with np.load(filename) as data:
            digests.add(sha256(data['detection_events'][:10000].tobytes()).hexdigest())
    with ZipFile(source) as archive:
        for group in groups(stage):
            path = fetch(source,archive,group)
            with np.load(path) as record:
                prior = location('sample_00/d5_at_q5_5/'+path.stem.split('-')[2]+'/r10')
                with np.load(prior) as base:
                    size = prepare(base)[0]
                    current = declarations(record['circuit'])
                    turns = [step for step in range(4) if declarations(base['circuit_ideal'],step)==current]
                    assert len(turns)==1, path
                digest = sha256(record['detection_events'][:10000].tobytes()).hexdigest()
                assert digest not in digests, path
                digests.add(digest)
                print(path.name, size, len(record['truth']), digest[:10], turns, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase', choices=['smoke','series'])
    acquire(parser.parse_args().phase)
