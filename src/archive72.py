from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from zipfile import ZipFile
from argparse import ArgumentParser
import requests
from experiment import DATA, np, save_npz
from venue_check.surface_replay import ArchiveReader


ROOT=DATA.parent/'willow72'
SIZES={1:(30152649005,30136812815),2:(11624820286,11589259696)}
BLOCK=3000000


class Directory(ArchiveReader):
    def __init__(self,number):
        self.size,self.offset=SIZES[number]
        self.position=0
        self.name=f'google_72Q_surface_code_d3_d5_set{number}'
        self.url='https://zenodo.org/records/13273331/files/'+self.name+'.zip?download=1'
        self.home=ROOT/f'set{number}'
        self.home.mkdir(exist_ok=True,parents=True)
        location=self.home/'directory.bin'
        if not location.exists():
            with ThreadPoolExecutor(3) as pool:
                data=b''.join(pool.map(lambda start:self.fetch(start,min(start+BLOCK,self.size)),range(self.offset,self.size,BLOCK)))
            assert len(data)==self.size-self.offset
            location.write_bytes(data)
        self.block=location.read_bytes()
        assert len(self.block)==self.size-self.offset

    def fetch(self,start,stop):
        interval=f'{start}-{stop-1}'
        for attempt in range(4):
            try:
                with requests.get(self.url,headers={'Range':'bytes='+interval},stream=True,timeout=(12,75)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {interval}/{self.size}':
                        raise IOError((interval,response.status_code))
                    chunk=response.content
                    if len(chunk)!=stop-start:
                        raise IOError(interval)
                    return chunk
            except (OSError,requests.RequestException):
                if attempt==3:
                    raise
                sleep(3**attempt)


def inventory(number):
    reader=Directory(number)
    with ZipFile(reader) as archive:
        groups=sorted(item for item in archive.namelist() if '/d5_' in item and item.endswith('obs_flips_actual.b8'))
        print(len(groups),groups[:3],groups[-2:])
        prefix=groups[0].rsplit('/',1)[0]+'/'
        print([(item.filename[len(prefix):],item.file_size) for item in archive.infolist() if item.filename.startswith(prefix)])
        for item in archive.namelist():
            if item.endswith('README.md'):
                (reader.home/'README.md').write_bytes(archive.read(item))
                break


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('number',type=int,choices=[1,2])
    inventory(parser.parse_args().number)
