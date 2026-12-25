import argparse
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests

from venue_check.surface_replay import ARCHIVE, ADDRESS, ArchiveReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'willow'
RESULTS = ROOT / 'results'
DECODERS = dict(base='correlated_matching_decoder_with_rl_optimized_prior',
                second='correlated_matching_decoder_with_si1000_prior',
                harmony='harmony_decoder_with_rl_optimized_prior',
                si_harmony='harmony_decoder_with_si1000_prior',
                libra='libra_decoder_with_rl_optimized_prior')
OBS = 'obs_flips_predicted.b8'
SMOKE = 'd5_at_q4_7/X/r30'
REAL = ['d3_at_q4_5','d3_at_q6_3','d3_at_q10_7','d5_at_q4_7','d5_at_q6_5','d5_at_q8_7','d7_at_q6_7']
LOCAL = threading.local()


def get_range(lo, hi):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for attempt in range(6):
        try:
            with LOCAL.session.get(ADDRESS, headers={'Range':f'bytes={lo}-{hi-1}'}, timeout=(12,60)) as response:
                if response.status_code == 429:
                    time.sleep(int(response.headers.get('Retry-After', 15)))
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {lo}-{hi-1}/5716907033':
                    raise IOError((response.status_code, response.headers.get('Content-Range')))
                if len(response.content) != hi-lo:
                    raise IOError('incomplete range')
                return response.content
        except (requests.RequestException, IOError) as exc:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


class CachedArchive(ArchiveReader):
    def __init__(self, tail):
        self.size = 5716907033
        self.position = 0
        self.offset = self.size - len(tail)
        self.block = tail

    def fetch(self, start, stop):
        return get_range(start, stop)


def read_members(reader, archive, names):
    spans = []
    for name in sorted(names, key=lambda key: archive.getinfo(key).header_offset):
        item = archive.getinfo(name)
        start = item.header_offset
        end = start + item.compress_size + len(name) + 512
        if spans and start-spans[-1][1] < 150000 and end-spans[-1][0] < 9000000:
            spans[-1][1] = end
            spans[-1][2].append(name)
        else:
            spans.append([start, end, [name]])
    out = {}
    for start, end, members in spans:
        reader.offset = start
        reader.block = get_range(start, min(reader.size, end))
        for name in members:
            out[names[name]] = archive.read(name)
    return out


def path_for(group, kind='votes'):
    return DATA / kind / (group.replace('/', '-') + '.npz')


def load(group, kind='votes'):
    with np.load(path_for(group, kind), allow_pickle=False) as record:
        return {key: record[key] for key in record.files}


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def acquire(tail, group, raw):
    if not hasattr(LOCAL, 'archive'):
        LOCAL.reader = CachedArchive(tail)
        LOCAL.archive = ZipFile(LOCAL.reader)
    prefix = f'{ARCHIVE}/{group}/'
    names = {}
    if not path_for(group).exists():
        names[prefix+'obs_flips_actual.b8'] = 'truth'
        for key, name in DECODERS.items():
            entry = prefix+'decoding_results/'+name+'/'+OBS
            if key == 'libra' and entry not in LOCAL.archive.NameToInfo:
                assert group.split('/')[-1] in ('r01','r13')
                continue
            names[entry] = key
    if raw and not path_for(group,'detectors').exists():
        for name in ['metadata.json','detection_events.b8','circuit_ideal.stim']:
            names[prefix+name] = name.split('.')[0]
        for key in ['base','second']:
            names[prefix+'decoding_results/'+DECODERS[key]+'/error_model.dem'] = key+'_dem'
    if names:
        blobs = read_members(LOCAL.reader, LOCAL.archive, names)
        arrays = {key:np.frombuffer(blob, np.uint8) for key,blob in blobs.items()}
        if 'truth' in arrays:
            votes = {key:arrays.pop(key) for key in ['truth',*DECODERS] if key in arrays}
            assert all(row.shape==(50000,) and row.max() == 1 for row in votes.values())
            save_npz(path_for(group),votes)
        if arrays:
            meta = json.loads(arrays['metadata'].tobytes())
            assert meta['shots']==50000 and meta['rounds']==int(group.split('/r')[1])
            arrays['detection_events'] = arrays['detection_events'].reshape(meta['shots'],-1)
            save_npz(path_for(group,'detectors'),arrays)
    return group


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['smoke','raw','all','partial','held','duration','longsmoke'], default='smoke')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    directory = DATA/'central_directory.bin'
    if not directory.exists():
        directory.write_bytes(get_range(5716907033-1860000,5716907033))
    tail = directory.read_bytes()
    with ZipFile(CachedArchive(tail)) as source:
        groups = sorted('/'.join(name.split('/')[1:4]) for name in source.namelist() if name.endswith('/obs_flips_actual.b8'))
    assert len(groups)==420
    raw = [f'{patch}/{basis}/r{depth}' for depth in (10,30) for patch in REAL for basis in ('X','Z')]
    manifest = {'doi':'10.5281/zenodo.13273331','url':ADDRESS,'size':5716907033,'decoders':DECODERS,'raw':raw,'groups':groups}
    selected = [SMOKE] if args.stage=='smoke' else raw if args.stage=='raw' else [group for group in groups if group not in raw]+raw
    if args.stage == 'partial':
        selected = [SMOKE.rsplit('/',1)[0]+'/r01']
    if args.stage == 'held':
        selected = [group for group in groups if group not in raw and group.endswith(('/r10','/r30'))]
        raw = selected
    if args.stage in ('duration','longsmoke'):
        selected = [group for group in groups if group.endswith('/r50') and group.split('/')[0] in REAL]
        raw = selected[:1] if args.stage=='longsmoke' else selected
        selected = raw
    failed = []
    with ThreadPoolExecutor(max_workers=min(args.workers,6,os.cpu_count() or 1)) as pool:
        jobs = {pool.submit(acquire,tail,group,group in raw):group for group in selected}
        for num,job in enumerate(as_completed(jobs),1):
            try:
                group = job.result()
                if num%10==0 or group in raw:
                    print(num,group,flush=True)
            except Exception as exc:
                print('failed',jobs[job],str(exc),flush=True)
                failed.append(jobs[job])
    manifest['raw'] = [group for group in groups if path_for(group,'detectors').exists()]
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    if failed:
        raise RuntimeError(failed)
    rec = load(SMOKE)
    assert (rec['base']!=rec['truth']).sum()==5365 and (rec['harmony']!=rec['truth']).sum()==4832
    print('CRC and vote smoke OK',load(SMOKE,'detectors')['detection_events'].shape)


if __name__ == '__main__':
    main()
