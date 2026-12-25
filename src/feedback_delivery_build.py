from shutil import copy2

from build import SOURCE, VENDOR, blossom, compile_sources, stim_units


def delivery():
    variant = SOURCE / 'communication'
    root = SOURCE / 'deps' / 'PyMatching-2.4.0' / 'src'
    stim = SOURCE / 'deps' / 'Stim-1.15.0' / 'src'
    core = root / 'pymatching' / 'sparse_blossom'
    units = [path for path in core.rglob('*.cc')
             if path.parent.name not in ('driver', 'diagram') and '.' not in path.stem]
    units.extend([core / 'driver' / 'mwpm_decoding.cc', core / 'driver' / 'user_graph.cc',
                  root / 'pymatching' / 'rand' / 'rand_gen.cc'])
    units.extend(stim_units(stim, 'feedback_transport'))
    units.append(variant / 'feedback_weighted.cpp')
    flags = ['-I', stim, '-I', SOURCE, '-include', 'cstdint', '-include', 'limits', '-include', 'algorithm']
    compile_sources('feedback_transport', root, units, flags, [], '.dll')
    (variant / 'vendor').mkdir(exist_ok=True)
    copy2(VENDOR / 'feedback_transport.dll', variant / 'vendor' / 'feedback_weighted.dll')


if __name__ == '__main__':
    blossom('feedback_paired')
    delivery()
