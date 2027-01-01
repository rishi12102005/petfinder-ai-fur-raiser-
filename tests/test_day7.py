from datetime import datetime, timezone
import numpy as np
import pytest
from tools.day7_engagement import evaluate, partition, design
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from v5_day7 import conditional, clean


def test_survival():
    p=conditional(np.array([[.1,.3,.2,.1,.3],[.2,.1,.7,0,0]]))
    np.testing.assert_allclose(p,[2/3,0])
    with pytest.raises(ValueError):
        conditional(np.array([[.5,.5,0,0,0]]))
    assert 'contact' in clean('Kucing 012-3456789')


def test_prospective_split():
    records=[]
    for i in range(10):
        year=2024 if i<5 else 2026
        records.append(dict(PetID=str(i),RescuerID=str(i),day7=True,model='same',
            y=i%2,score=.35+.25*(i%2),impression=8,visit=4,unique_visitors=2,inquiry=1,reply=1,
            published=f'{year}-01-01T00:00:00Z',observed=f'{year}-03-01T00:00:00Z'))
    records[3]['observed']='2025-03-01T00:00:00Z'
    records[5]['RescuerID']='3'
    cutoff=datetime(2025,1,1,tzinfo=timezone.utc)
    report=evaluate(records,cutoff)
    assert report['train']==4 and report['test']==4 and report['excluded']==2
    assert np.array_equal(design(records),design([dict(r,y=1-r['y']) for r in records]))
    with pytest.raises(ValueError):
        partition(records+records,cutoff)
