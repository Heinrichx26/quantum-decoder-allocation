from build import blossom, compile_sources, external, SOURCE


if __name__ == '__main__':
    compile_sources('feedback_walk', SOURCE, [SOURCE / 'feedback_walk.cpp'], [], [], '.dll')
    blossom('feedback_comparison')
    external('feedback_reference')
    external('feedback_reduced')
