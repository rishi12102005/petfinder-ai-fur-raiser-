import numpy as np
import pandas as pd
import pytest
from tools.all123_features import corrected_listing_features
from tools.v7_photo import fit


def test_listing_semantics():
    df=pd.DataFrame(dict(Type=[2,2,2,1,1,1],Breed1=[264,265,266,307,101,0],
                         Breed2=[0,0,266,307,101,0],Name=[""]*6,
                         Description=["hotel","tel","injured","2018","012-3456789","shelter"]))
    for col in "Age Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt".split():
        df[col]=1
    x=corrected_listing_features(df)
    assert x.single_named_breed.tolist()==[0,0,0,0,1,0]
    assert x.is_mixed_breed.tolist()==[0,0,0,1,0,0]
    assert x.has_contact.tolist()==[0,1,0,0,1,0]
    assert x.has_medical.tolist()==[0,0,1,0,0,0]
    assert "is_purebred" not in x


def test_photo_holdout():
    s=np.eye(4)
    y=np.arange(4)+1
    a=y<3
    p=fit(s,s,y,a,~a,.5,1.)[0]
    y[~a]=100
    np.testing.assert_array_equal(p,fit(s,s,y,a,~a,.5,1.)[0])
    with pytest.raises(ValueError):
        fit(s,s,y,a,a,.5,1.)
