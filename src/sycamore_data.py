from experiment import DATA
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from zipfile import ZipFile
import requests
import time


HOME=DATA.parent/'sycamore'
NAME='google_qec3v5_experiment_data.zip'
ARCHIVE=HOME/NAME
URL='https://zenodo.org/records/6804040/files/'+NAME
LENGTH=315490804
CHECKSUM='a7fd8b481c3087090093106382dc217d'
CHUNK=5000000


def part(start):
    stop=min(start+CHUNK,LENGTH)
    path=HOME/f'{start}.part'
    if path.exists() and path.stat().st_size==stop-start:
        return path
    interval=f'{start}-{stop-1}'
    for attempt in range(6):
        try:
            with requests.get(URL,headers={'Range':'bytes='+interval},timeout=(10,65),stream=True) as response:
                response.raise_for_status()
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {interval}/{LENGTH}':
                    raise IOError(response.status_code)
                data=response.content
                if len(data)!=stop-start:
                    raise IOError('partial data')
                path.write_bytes(data)
                return path
        except (requests.RequestException,IOError):
            if attempt==5:
                raise
            time.sleep(2**attempt)


def acquire():
    HOME.mkdir(parents=True,exist_ok=True)
    if not ARCHIVE.exists():
        with ThreadPoolExecutor(4) as pool:
            paths=list(pool.map(part,range(0,LENGTH,CHUNK)))
        digest=md5()
        pending=ARCHIVE.with_suffix('.pending')
        with pending.open('wb') as stream:
            for path in paths:
                data=path.read_bytes()
                digest.update(data)
                stream.write(data)
        assert digest.hexdigest()==CHECKSUM
        pending.replace(ARCHIVE)
        for path in paths:
            path.unlink()
    with ARCHIVE.open('rb') as stream:
        digest=md5()
        for data in iter(lambda:stream.read(CHUNK),b''):
            digest.update(data)
        assert digest.hexdigest()==CHECKSUM
    with ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        print(len(archive.namelist()),digest.hexdigest())


if __name__=='__main__':
    acquire()
