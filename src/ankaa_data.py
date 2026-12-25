from hashlib import md5
from pathlib import Path
from argparse import ArgumentParser
from time import sleep
import requests


ROOT=Path(__file__).resolve().parents[1]/'data'/'ankaa'
STUDY='https://zenodo.org/records/15364358/files/'
FILES={'fig4b_decoding_response_time.csv':'2d590ae96377117481b4eb872fed33d9',
       'fast_feedback_raw_data.h5':'3b2503a80f2b92916660489e2f07e880',
       'decoder_timings_each_repetition.csv':'ec6e10f742b7c29627dad8ff9a97a592',
       'lep_fpga.txt':'0a27b8bf75f8fc2bc1aeb8803240ae83',
       'mean_decoding_time.txt':'a974fc5bde3b75a275d0ebd14a7ea7e0',
       'stability_8_without_resets_raw_data.h5':'721b7368a819e13eb404fea5154744a4'}


def acquire(name):
    location=ROOT/name
    if location.exists():
        if md5(location.read_bytes()).hexdigest()!=FILES[name]:
            raise IOError('Checksum error: '+name)
        return location
    for attempt in range(3):
        try:
            response=requests.get(STUDY+name+'?download=1',timeout=(15,60))
            response.raise_for_status()
            if md5(response.content).hexdigest()!=FILES[name]:
                raise IOError('Checksum error: '+name)
            ROOT.mkdir(parents=True,exist_ok=True)
            location.write_bytes(response.content)
            return location
        except (OSError,requests.RequestException):
            if attempt==2:
                raise
            sleep(2**attempt)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=['smoke','feedback'])
    stage=parser.parse_args().stage
    for filename in list(FILES)[:1 if stage=='smoke' else 3]:
        stored=acquire(filename)
        print(stored.name,stored.stat().st_size,flush=True)
