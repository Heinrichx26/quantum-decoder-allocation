from ldpc import BpLsdDecoder


def make(matrices):
    return BpLsdDecoder(matrices.check_matrix,error_channel=matrices.priors.tolist(),
                        bp_method='minimum_sum',max_iter=30,ms_scaling_factor=0.625,schedule='parallel',
                        lsd_method='LSD_0',lsd_order=0)
