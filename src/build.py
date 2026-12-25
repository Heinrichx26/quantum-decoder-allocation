import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

SOURCE = Path(__file__).parent
VENDOR = SOURCE/'vendor'


def compile_sources(name, root, sources, flags, libraries, extension):
    target=VENDOR/(name+extension)
    objects=VENDOR/'build'/name
    objects.mkdir(exist_ok=True,parents=True)
    def compile_unit(source):
        out=objects/(source.stem+'.o')
        if not out.exists() or out.stat().st_mtime < source.stat().st_mtime or source.parent==SOURCE:
            subprocess.run(['g++','-c','-O3','-DNDEBUG','-std=c++20','-fno-strict-aliasing','-I',root,*flags,source,'-o',out],check=True)
        return out
    with ThreadPoolExecutor(5) as pool:
        files=list(pool.map(compile_unit,sources))
    subprocess.run(['g++','-shared','-static','-o',target,*files,*libraries],check=True)
    print(target.name, target.stat().st_size)


def forest():
    root=next((SOURCE/'deps').glob('BPOTF-*'))/'src'
    base=Path(sys.base_prefix)
    name='python'+str(sys.version_info.major)+str(sys.version_info.minor)
    flags=['-I',VENDOR/'pybind11'/'include','-I',base/'include','-DBPOTF_VERSION="da6caa4"','-include','cstdint']
    sources=[path for path in root.rglob('*.cpp') if path.name!='main_test.cpp']
    compile_sources('BPOTF',root,sources,flags,[base/(name+'.dll')],'.pyd')


def gari():
    source=next((SOURCE/'deps').glob('gari-nms-*'))/'my_decoders'/'hbp_decoder_v2.c'
    subprocess.run(['gcc','-O3','-shared','-static-libgcc','-fopenmp','-o',VENDOR/'hbp.dll',source],check=True)


def blossom(target='passes', assignment=False):
    root=SOURCE/'deps'/'PyMatching-2.4.0'/'src'
    core=root/'pymatching'/'sparse_blossom'
    sources=[path for path in core.rglob('*.cc') if path.parent.name not in ('driver','diagram') and '.' not in path.stem]
    flags = ['-include','cstdint','-include','limits']
    if assignment:
        flags.append('-DCOMPARE_ASSIGNMENT')
    compile_sources('assignment' if assignment else target,root,sources+[SOURCE/(target+'.cpp')],flags,[],'.dll')


def service():
    blossom('service')


def windows():
    blossom('windows')


def capacity():
    blossom('capacity')


def region_check():
    blossom('region_check')


def external(target='external'):
    deps=SOURCE/'deps'
    root=deps/'PyMatching-2.4.0'/'src'
    stim=deps/'Stim-1.15.0'/'src'
    core=root/'pymatching'/'sparse_blossom'
    sources=[path for path in core.rglob('*.cc') if path.parent.name not in ('driver','diagram') and '.' not in path.stem]
    sources.extend([core/'driver'/'mwpm_decoding.cc',core/'driver'/'user_graph.cc',root/'pymatching'/'rand'/'rand_gen.cc'])
    flags=['-I',stim,'-include','cstdint','-include','limits','-include','algorithm']
    compile_sources(target,root,sources+stim_units(stim,'external')+[SOURCE/(target+'.cpp')],flags,[],'.dll')


def trellis():
    compile_sources('trellis',SOURCE,[SOURCE/'local_sum.cpp'],[],[],'.dll')


def incremental():
    compile_sources('incremental',SOURCE,[SOURCE/'local_sum.cpp'],[],[],'.dll')


def hamld():
    deps=SOURCE/'deps'
    root=next(deps.glob('hamld-*'))/'src'/'cpp'/'main'
    stim=deps/'Stim-1.15.0'/'src'
    base=Path(sys.base_prefix)
    library='python'+str(sys.version_info.major)+str(sys.version_info.minor)+'.dll'
    flags=['-I',VENDOR/'pybind11'/'include','-I',base/'include','-I',SOURCE/'hamld_includes','-I',stim,
           '-I',deps/'boost','-I',deps/'robin-map-1.3.0'/'include','-include','cstdint','-include','algorithm']
    sources=list(root.glob('*.cc'))+stim_units(stim,'hamld_serial')
    compile_sources('hamld_serial',root,sources,flags,[base/library],'.pyd')
    (VENDOR/'hamld_serial.pyd').replace(VENDOR/'hamld_pybind11.pyd')


def stim_units(stim,target):
    names=['dem/dem_instruction','dem/detector_error_model','util_bot/arg_parse']
    helpers=VENDOR/'build'/target/'stim_helpers.cc'
    helpers.parent.mkdir(parents=True,exist_ok=True)
    content=['#include "stim.h"','using namespace stim;']
    for unit,method in [('circuit','vec_pad_add_mul'),('circuit_instruction','write_tag_escaped_string_to')]:
        original=(stim/'stim'/'circuit'/(unit+'.cc')).read_text(encoding='utf8')
        start=original.index('void stim::'+method+'(')
        content.append(original[start:original.index('\n}',start)+2])
    helpers.write_text('\n'.join(content),encoding='utf8')
    return [stim/'stim'/(item+'.cc') for item in names]+[helpers]


if __name__ == '__main__' and sys.argv[1]=='feedback':
    blossom('feedback')
elif __name__ == '__main__' and sys.argv[1]=='assignment':
    blossom('feedback', assignment=True)
elif __name__ == '__main__':
    {'forest':forest,'blossom':blossom,'gari':gari,'trellis':trellis,'incremental':incremental,'hamld':hamld,'service':service,'windows':windows,'capacity':capacity,'region_check':region_check,'external':external}[sys.argv[1]]()
