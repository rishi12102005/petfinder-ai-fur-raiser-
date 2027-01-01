import numpy as np
import pytest
from tools.v4_repairs import locked, pairs, threshold


def test_cross_fold_component_rejected():
    with pytest.raises(ValueError):
        locked(np.array([1,1]),np.array([2,3]))


def test_rank_pairs():
    owner = np.repeat([1,2,3],20)
    y = np.tile([0,1],30)
    i,j = pairs(owner,y).T
    assert len(i)==96 and np.all(owner[i]==owner[j])
    assert np.all(y[i]>y[j])


def test_threshold_abstains_and_keeps_ties():
    p = np.ones(100)
    assert threshold(np.arange(100)<80,p) is None
    assert threshold(np.ones(100),p)==1


def test_rank_ignores_outer_labels():
    from tools.v4_nested_rank import rank_column
    folds = np.repeat([1,2,3,4], 8)
    x = np.arange(32).reshape(-1,1)
    y = np.arange(32)%2
    before = rank_column(x,x,folds,y,folds,1)
    y[folds==1] ^= 1
    np.testing.assert_allclose(before,rank_column(x,x,folds,y,folds,1))


def test_profile_held_out_labels():
    from tools.v4_repairs import crossfit_profile
    folds = np.repeat(np.arange(3), 10)
    x = np.arange(60).reshape(30, 2)
    y = np.arange(30)%2
    before = crossfit_profile(x,y,folds)
    y[folds==1] ^= 1
    np.testing.assert_allclose(before[folds==1],crossfit_profile(x,y,folds)[folds==1])


def test_partition():
    from tools.v4_repairs import validate_partition
    f = np.repeat(np.arange(4), 4)
    validate_partition(f,f>0,[1,2,3])
    for inner in ([1,2,2],[1,2],[0,1,2,3]):
        with pytest.raises(ValueError):
            validate_partition(f,f>0,inner)
    mask = f>0
    mask[-1] = False
    with pytest.raises(ValueError):
        validate_partition(f,mask,[1,2,3])


def test_cache_rejects_corruption(tmp_path):
    from tools.v4_repairs import checked_photos
    ids = ["a","b"]
    path = tmp_path/"v3_ad_photos_123.npz"
    data = dict(pet=ids)
    for k in "123":
        data["U"+k] = np.zeros((2,768))
        data["has"+k] = np.zeros(2,bool)
    np.savez(path,**data)
    checked_photos(ids,tmp_path,tmp_path)
    with pytest.raises(ValueError,match="order"):
        checked_photos(ids[::-1],tmp_path,tmp_path)
    (tmp_path/"a-1.jpg").touch()
    with pytest.raises(ValueError,match="presence"):
        checked_photos(ids,tmp_path,tmp_path)
    data["has1"][0] = True
    data["U1"][0,0] = np.nan
    np.savez(path,**data)
    with pytest.raises(ValueError,match="embedding"):
        checked_photos(ids,tmp_path,tmp_path)
