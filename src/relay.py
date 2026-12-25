from relay_bp import RelayDecoderF32


def make(matrices):
    return RelayDecoderF32(matrices.check_matrix.tocsr(),error_priors=matrices.priors.astype(float),
                           gamma0=0.1,pre_iter=80,num_sets=300,set_max_iter=60,
                           gamma_dist_interval=(-0.24,0.66),stop_nconv=1,seed=0)
