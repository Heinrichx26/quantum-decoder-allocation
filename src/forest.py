import numpy as np
import BPOTF


class Forest:
    def __init__(self,matrices):
        self.data=BPOTF.DemData()
        self.data.priors=matrices.priors.astype(np.float64)
        for field,source in [('obs_matrix','observables_matrix'),('phen_obs_matrix','edge_observables_matrix'),
                             ('phen_check_matrix','edge_check_matrix'),('transfer_matrix','hyperedge_to_edge_matrix')]:
            setattr(self.data,field,getattr(matrices,source).toarray('F').astype(np.uint8))
        self.engine=BPOTF.OBPOTF(matrices.check_matrix,0.001,BPOTF.NoiseType.E_CLN,None,
                                  np.array([30,100,100],np.int32),self.data)

    def __call__(self,syndrome):
        output=self.engine.decode(syndrome)
        return int(output[0]),bool(self.engine.has_converged())
