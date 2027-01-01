import numpy as np
import pandas as pd
import pytest
from tools.v6_train import quarantine


def test_hash_quarantine():
    images=pd.DataFrame({"record_id":list("abcdefghi"),"dataset":["adoption"]*7+["pawpularity","adoption"],
        "split":["train"]*8+["test"],"sha256":["x","x","y","y","z","q","r","z","q"]})
    assert quarantine(images,list("abcdefg"),[1,2,2,2,1,1,1])==set("abef")


def test_no_ambiguous_join():
    with pytest.raises(ValueError,match="duplicate"):
        quarantine(pd.DataFrame(),["abc","abc"],[1,2])
