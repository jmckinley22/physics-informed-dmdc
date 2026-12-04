"""Create native reference values for the browser worker smoke check."""
import json
from pathlib import Path
import numpy as np
from dmdc import fit_dmdc
from lqr_controller import design_lqr
from structural_mismatch import DragPendulumEnv

rng=np.random.default_rng(20261201)
A=np.array([[.9,.1],[-.2,.8]])
B=np.array([[.1],[.3]])
X=rng.normal(size=(2,80)); U=rng.normal(size=(1,80)); Xn=A@X+B@U
model=fit_dmdc(X,Xn,U)
lqr=design_lqr(np.array([[1,.05],[.75,1]]),np.array([[.0075],[.15]]),np.diag([1.,.1]),np.array([[.001]]))
env=DragPendulumEnv(.5);env.state=np.array([.7,1.4]);env.step(np.array([.3]));drag_state=env.observed_state().tolist()
fixture={'seed':20261201,'X':X.tolist(),'U':U.tolist(),'Xn':Xn.tolist(),'dmdc':{'A':model.A.tolist(),'B':model.B.tolist(),'rmse':model.reconstruction_rmse},'lqr':{'A':[[1,.05],[.75,1]],'B':[[.0075],[.15]],'Q':[[1,0],[0,.1]],'R':[[.001]],'K':lqr.K.tolist(),'stable':lqr.stable},'pendulum':{'initial':[.7,1.4],'action':.3,'drag':.5,'expected':drag_state}}
(Path(__file__).parent/'test-fixtures'/'feasibility_reference.json').write_text(json.dumps(fixture,separators=(',',':')))
print('Wrote native reference fixture')

# Shared drag-model fixture uses native training snapshots and a held-out episode.
from experiments.structural_mismatch import collect
from structural_mismatch import fit_models, predict_batch

train_states, train_actions = collect(.5, 231, 1, 100)
test_states, test_actions = collect(.5, 491, 1, 12)
models, _ = fit_models(train_states, train_actions)

def snapshots(states, actions):
    return {'X': states[0, :-1].T.tolist(), 'Xn': states[0, 1:].T.tolist(),
            'U': actions[0].T.tolist()}

paths = {}
for name, fitted in models.items():
    x = test_states[0, 0].reshape(1, 2)
    path = [x[0].tolist()]
    for action in test_actions[0]:
        x = predict_batch(fitted, x, action)
        path.append(x[0].tolist())
    paths[name] = path
reference = {
    'input': {'train': snapshots(train_states, train_actions),
              'test': snapshots(test_states, test_actions),
              'forecast_horizon': 12, 'drag': .5},
    'paths': paths,
}
(Path(__file__).parent / 'test-fixtures' / 'drag_reference.json').write_text(
    json.dumps(reference, separators=(',', ':')) + '\n'
)
