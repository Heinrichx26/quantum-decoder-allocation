from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import zlib
from zipfile import ZipFile
import json
from experiment import np, save_npz
from records import DECODERS, OBS
from archive72 import Directory, ROOT
import stim


def cases(stage):
    samples={'smoke':range(1),'pilot':range(1,5),'series':range(5,21)}[stage]
    return [f'sample_{number:02d}/d5_at_q5_5/{basis}/r10' for number in samples for basis in ('X','Z')]


def location(group):
    return ROOT/'set1'/'shots'/(group.replace('/','-')+'.npz')


def validate(data):
    metadata=json.loads(data['metadata'].tobytes())
    count=metadata['shots']
    assert metadata['rounds']==10 and count==50000
    circuit=stim.Circuit(data['circuit_ideal'].tobytes().decode())
    def bits(key,width):
        return np.unpackbits(data[key].reshape(count,-1),bitorder='little',axis=1,count=width).astype(bool)
    events,truth=circuit.compile_m2d_converter().convert(measurements=bits('measurements',circuit.num_measurements),
        sweep_bits=bits('sweep_bits',circuit.num_sweep_bits),separate_observables=True)
    assert np.array_equal(np.packbits(events,axis=1,bitorder='little'),data['detection_events'].reshape(count,-1))
    assert np.array_equal(truth[:,0],data['truth'])
    for key in ('base','second','harmony','si_harmony'):
        assert data[key].shape==(count,) and data[key].max()==1


def acquire(source,archive,group):
    path=location(group)
    if path.exists():
        with np.load(path) as data:
            validate(data)
        return path.name
    prefix=source.name+'/'+group+'/'
    required={'truth':'obs_flips_actual.b8','detection_events':'detection_events.b8','metadata':'metadata.json',
        'circuit_ideal':'circuit_ideal.stim','measurements':'measurements.b8','sweep_bits':'sweep_bits.b8'}
    for key in ('base','second','harmony','si_harmony'):
        origin='decoding_results/'+DECODERS[key]+'/'
        required[key]=origin+OBS
        if key in ('base','second'):
            required[key+'_dem']=origin+'error_model.dem'
    entries={key:archive.getinfo(prefix+name) for key,name in required.items()}
    lower=min(item.header_offset for item in entries.values())
    upper=max(item.header_offset+len(item.filename)+item.compress_size+512 for item in entries.values())
    assert upper-lower<8000000
    block=source.fetch(lower,upper)
    content={}
    for key,item in entries.items():
        start=item.header_offset-lower
        header=np.frombuffer(block,dtype='<u2',count=2,offset=start+26)
        assert block[start:start+4]==b'PK\x03\x04'
        assert block[start+30:start+30+int(header[0])].decode()==item.filename
        begin=start+30+int(header.sum())
        payload=block[begin:begin+item.compress_size]
        assert item.compress_type in (0,8)
        raw=zlib.decompress(payload,-15) if item.compress_type else payload
        assert len(raw)==item.file_size and zlib.crc32(raw)==item.CRC
        content[key]=np.frombuffer(raw,np.uint8)
    validate(content)
    content['detection_events']=content['detection_events'].reshape(50000,-1)
    save_npz(path,content)
    return path.name


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('smoke','pilot','series'))
    stage=parser.parse_args().stage
    source=Directory(1)
    with ZipFile(source) as archive, ThreadPoolExecutor(3) as pool:
        for result in pool.map(lambda group:acquire(source,archive,group),cases(stage)):
            print(result,flush=True)
