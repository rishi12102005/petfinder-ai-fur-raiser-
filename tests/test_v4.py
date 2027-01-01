import numpy as np
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from v4_screen import folds, stack


def test_rescuer_folds_and_boundary_model():
    rng=np.random.default_rng(45)
    owners=np.repeat(np.arange(100),5)
    speed=np.tile(np.arange(5),100)
    x=rng.normal(size=(len(speed),5))
    seen=np.zeros(len(speed),int)
    for tr,va in folds(owners):
        assert set(owners[tr]).isdisjoint(owners[va])
        seen[va]+=1
        direct,mix=stack(x[tr],x[va],speed[tr])
        for p in (direct,mix):
            assert p.shape==(len(va),)
            assert np.all((p>=0)&(p<=1))
    assert np.all(seen==1)


def test_boundary_identity_at_constant_features():
    speed=np.repeat(np.arange(5),[4,8,10,6,12])
    direct,mix=stack(np.zeros((len(speed),2)),np.zeros((3,2)),speed)
    for p in direct,mix:
        np.testing.assert_allclose(p,(speed>=3).mean(),atol=.001)
