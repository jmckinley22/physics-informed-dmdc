import numpy as np

try:
    import pytest
except ImportError:
    pytest = None
from dmd import fit_dmd

def test_dmd_recovers_exact_linear_map():
    A=np.diag([.5,.1]); X=np.array([[1.,2.,3.,4.],[2.,-1.,1.,3.]])
    result=fit_dmd(X,A@X)
    np.testing.assert_allclose(result.A,A,atol=1e-12)
    np.testing.assert_allclose(np.sort(result.eigenvalues),[.1,.5])

def test_invalid_rank_rejected():
    if pytest is None: raise RuntimeError("pytest is required for assertion helpers")
    with pytest.raises(ValueError): fit_dmd(np.eye(2),np.eye(2),rank=3)
