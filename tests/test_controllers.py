import numpy as np
from lqr_controller import design_lqr, lqr_action

def test_lqr_stabilizes_double_integrator():
    A=np.array([[1.,1.],[0.,1.]]); B=np.array([[0.],[1.]])
    result=design_lqr(A,B,np.eye(2),np.eye(1),require_stable=True)
    assert result.stable and result.controllability_rank==2
    assert lqr_action(result,np.array([2.,0.]),-np.ones(1),np.ones(1)).shape==(1,)
