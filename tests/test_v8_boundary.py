import numpy as np
from tools.v8_boundary import specialist, shrink_only


def test_outer_speed_is_hidden():
    f=np.repeat(np.arange(4),10)
    x=np.arange(80).reshape(-1,2)
    y=np.tile([2,3],20)
    ref=specialist(x,y,f)
    y[f==0]=4
    np.testing.assert_allclose(ref[f==0],specialist(x,y,f)[f==0])


def test_no_expansion():
    x=np.array([10.,20.,30.])
    result=shrink_only(x,2*x,x)
    np.testing.assert_allclose(result,[30,40,50])
