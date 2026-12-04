"""Reproduce Proctor et al. (2016), Section 4.1, and verify joint recovery.

https://doi.org/10.1137/15M1013857
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from dmd import fit_dmd
from dmdc import fit_dmdc, fit_dmdc_known_B
from plotting import eigenvalue_comparison

def run(output="results"):
    A=np.diag([1.5,0.1]); B=np.array([[1.0],[0.0]])
    x=np.array([4.0,7.0]); states=[x.copy()]; actions=[]
    for _ in range(4):
        u=np.array([-x[0]]); actions.append(u); x=A@x+B@u; states.append(x.copy())
    states=np.column_stack(states); U=np.column_stack(actions); X,Xn=states[:,:-1],states[:,1:]
    standard=fit_dmd(X,Xn); corrected=fit_dmdc_known_B(X,Xn,U,B)
    # The two state coordinates decay at distinct rates, so X is full row-rank
    # and standard DMD recovers the closed-loop matrix exactly.
    np.testing.assert_allclose(standard.A,A+B@np.array([[-1.0,0.0]]),atol=1e-11)
    np.testing.assert_allclose(np.linalg.eigvals(standard.A),[0.5,0.1],atol=1e-11)
    np.testing.assert_allclose(np.sort(standard.eigenvalues),[0.1,0.5],atol=1e-11)
    np.testing.assert_allclose(corrected,A,atol=1e-11)
    rng=np.random.default_rng(17); A2=np.array([[.78,.08],[-.04,.68]]); B2=np.array([[.35,.08],[.12,-.24]])
    xs=[]; us=[]; x=rng.normal(size=2)
    for _ in range(1000):
        u=rng.normal(size=2); xs.append(x); us.append(u); x=A2@x+B2@u
    XX,UU=np.array(xs).T,np.array(us).T; Xnext=A2@XX+B2@UU
    joint=fit_dmdc(XX,Xnext,UU)
    np.testing.assert_allclose(joint.A,A2,atol=1e-10); np.testing.assert_allclose(joint.B,B2,atol=1e-10)
    out=Path(output); (out/"tables").mkdir(parents=True,exist_ok=True); (out/"figures").mkdir(parents=True,exist_ok=True)
    eigenvalue_comparison(np.linalg.eigvals(A),standard.eigenvalues,np.linalg.eigvals(corrected),out/"figures/paper_eigenvalues.png")
    with (out/"tables/paper_reproduction.txt").open("w") as f:
        f.write(f"DMD closed-loop A:\n{standard.A}\nDMDc recovered open-loop A:\n{corrected}\n")
        f.write(f"DMD eigenvalues: {standard.eigenvalues}\nJoint synthetic A error: {np.linalg.norm(joint.A-A2):.3e}\nJoint synthetic B error: {np.linalg.norm(joint.B-B2):.3e}\n")
    return standard,corrected,joint

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output",default="results"); run(p.parse_args().output)
