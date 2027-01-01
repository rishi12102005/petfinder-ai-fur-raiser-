import numpy as np
import pytest
from tools.v5_challengers import binary, kernel_predict


def test_no_test_targets_in_kernel():
    x = np.eye(4)
    a = np.array([True,True,False,False])
    y = np.array([30,50,80,90])
    first = kernel_predict(x,y,a,~a,1)[0]
    y[~a] = 1
    np.testing.assert_array_equal(first,kernel_predict(x,y,a,~a,1)[0])
    with pytest.raises(ValueError):
        kernel_predict(x,y,a,a,1)


def test_invalid_probability():
    for value in (np.nan,-.01,1.01):
        with pytest.raises(ValueError):
            binary(np.array([0,1]),np.array([0,value]))
