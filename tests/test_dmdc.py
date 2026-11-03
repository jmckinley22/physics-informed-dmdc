import numpy as np
import pytest
from dmdc import fit_dmdc, fit_dmdc_known_B

def data(seed=2):
    rng=np.random.default_rng(seed); A=np.array([[.8,.1],[-.1,.65]]); B=np.array([[.3],[.2]])
    X=rng.normal(size=(2,300)); U=rng.normal(size=(1,300)); return A,B,X,U,A@X+B@U

def test_joint_dmdc_exact_recovery():
    A,B,X,U,Xn=data(); result=fit_dmdc(X,Xn,U)
    np.testing.assert_allclose(result.A,A,atol=1e-12); np.testing.assert_allclose(result.B,B,atol=1e-12)
    assert result.A.shape==(2,2) and result.B.shape==(2,1)
    np.testing.assert_allclose(np.sort(result.eigenvalues),np.sort(np.linalg.eigvals(A)))

def test_known_B_and_direct_least_squares():
    A,B,X,U,Xn=data(); np.testing.assert_allclose(fit_dmdc_known_B(X,Xn,U,B),A,atol=1e-12)
    direct=np.linalg.lstsq(np.vstack((X,U)).T,Xn.T,rcond=None)[0].T
    result=fit_dmdc(X,Xn,U); np.testing.assert_allclose(np.hstack((result.A,result.B)),direct,atol=1e-12)

def test_rank_and_shape_checks():
    A,B,X,U,Xn=data()
    with pytest.raises(ValueError): fit_dmdc(X,Xn,U,p=4)
    with pytest.raises(ValueError): fit_dmdc(X,Xn[:,:-1],U)

def test_reduced_prediction_projection():
    A,B,X,U,Xn=data(); result=fit_dmdc(X,Xn,U,r=1)
    x=X[:,0]; u=U[:,0]
    predicted=result.basis@(result.A_reduced@(result.basis.T@x)+result.B_reduced@u)
    assert predicted.shape==(2,)

def test_affine_offset_is_recovered():
    rng=np.random.default_rng(21); X=rng.normal(size=(3,150)); U=rng.normal(size=(1,150))
    A=np.diag([.4,.6,.8]); B=np.ones((3,1))*.1; offset=np.array([.01,-.02,.03])
    result=fit_dmdc(X,A@X+B@U+offset[:,None],U,affine=True)
    np.testing.assert_allclose(result.affine_offset,offset,atol=1e-12)

def test_original_paper_example_distinguishes_closed_loop_and_open_loop():
    from dmd import fit_dmd
    A=np.diag([1.5,.1]);B=np.array([[1.],[0.]])
    state=np.array([4.,7.]);xs=[state.copy()];us=[]
    for _ in range(4):
        u=np.array([-state[0]]);us.append(u);state=A@state+B@u;xs.append(state.copy())
    X=np.column_stack(xs[:-1]);Xn=np.column_stack(xs[1:]);U=np.column_stack(us)
    ordinary=fit_dmd(X,Xn)
    np.testing.assert_allclose(np.sort(ordinary.eigenvalues),[.1,.5],atol=1e-12)
    np.testing.assert_allclose(fit_dmdc_known_B(X,Xn,U,B),A,atol=1e-12)
