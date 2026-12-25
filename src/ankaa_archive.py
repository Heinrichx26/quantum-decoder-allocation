from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from time import sleep,perf_counter
from ankaa_data import ROOT,FILES,STUDY,acquire
import requests


LENGTH=740847472
NAME='stability_8_without_resets_raw_data.h5'
BLOCK=4*1024*1024


def read_segment(start):
    stop=min(start+BLOCK,LENGTH)
    cache=ROOT/'segments'/str(start)
    if cache.exists() and cache.stat().st_size==stop-start:
        return cache
    request=f'{start}-{stop-1}'
    for attempt in range(5):
        try:
            with requests.get(STUDY+NAME+'?download=1',headers={'Range':'bytes='+request},timeout=(12,60),stream=True) as response:
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {request}/{LENGTH}':
                    raise IOError((response.status_code,request))
                payload=response.content
                assert len(payload)==stop-start
                cache.write_bytes(payload)
                return cache
        except (OSError,requests.RequestException):
            if attempt==4:
                raise
            sleep(2**attempt)


def collect(stage):
    for name in ['lep_fpga.txt','mean_decoding_time.txt']:
        acquire(name)
    begin=perf_counter()
    (ROOT/'segments').mkdir(exist_ok=True)
    target=ROOT/NAME
    if target.exists():
        with target.open('rb') as stream:
            import hashlib
            assert hashlib.file_digest(stream,'md5').hexdigest()==FILES[NAME]
        return
    offsets=list(range(0,LENGTH,BLOCK))
    with ThreadPoolExecutor(4) as pool:
        if stage=='smoke':
            samples=list(pool.map(read_segment,[offsets[0],offsets[-1]]))
            assert samples[0].read_bytes()[:8]==bytes.fromhex('894844460d0a1a0a')
            print(sum(name.stat().st_size for name in samples),'bytes',round(perf_counter()-begin,1),'seconds')
            return
        temporary=ROOT/(NAME+'.part')
        digest=md5()
        with temporary.open('wb') as archive:
            for counter,filename in enumerate(pool.map(read_segment,offsets),1):
                data=filename.read_bytes()
                digest.update(data)
                archive.write(data)
                if counter%16==0:
                    print(counter,len(offsets),round(perf_counter()-begin,1),flush=True)
    if digest.hexdigest()!=FILES[NAME]:
        raise IOError('Checksum error: '+NAME)
    temporary.replace(target)
    for offset in offsets:
        (ROOT/'segments'/str(offset)).unlink()
    print(digest.hexdigest(),round(perf_counter()-begin,1))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','full'])
    collect(parser.parse_args().stage)
