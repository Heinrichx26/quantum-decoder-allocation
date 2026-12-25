from build import SOURCE, blossom, compile_sources, external


if __name__=='__main__':
    blossom('feedback_rank_test')
    blossom('feedback_peer')
    blossom('feedback_order')
    for target in ['feedback_post_test','feedback_weighted_check']:
        compile_sources(target, SOURCE, [SOURCE/(target+'.cpp')], [], [], '.dll')
    external('feedback_weighted')
