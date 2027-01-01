import json
from datetime import datetime,timezone

import numpy as np

from tools.day7_engagement import evaluate, predict_week
from tools.prospective import evaluate as followup


def test_incomplete_tracking_is_not_zero(tmp_path):
    frozen=[dict(PetID=k,RescuerID=k,published='2024-01-01T00:00:00Z',
                 frozen='2024-01-01T00:01:00Z',model='v9',score=.6) for k in 'ab']
    outcomes=[dict(PetID=k,status='active',observed='2024-03-01T00:00:00Z') for k in 'ab']
    out=tmp_path/'features.jsonl'
    followup(frozen,outcomes,[],out,[{'PetID':'a','complete':True}])
    assert json.loads(out.read_text())['PetID']=='a'
    assert len(out.with_suffix('.roster.jsonl').read_text().splitlines())==2


def test_week_export_and_prior_rescuer_exclusion(tmp_path):
    batch=[]
    for i in range(48):
        year=2024 if i<24 else 2026
        batch.append(dict(PetID=str(i),RescuerID=str(i),day7=True,model='v9',y=i%2,
                          score=.5,impression=100,visit=8,unique_visitors=4,inquiry=i%3,reply=i%2,
                          published=f'{year}-01-01T00:00:00Z',observed=f'{year}-03-01T00:00:00Z'))
    export=tmp_path/'frozen.json'
    report=evaluate(batch,datetime(2025,1,1,tzinfo=timezone.utc),['24'],export)
    assert report['test']==23
    p=predict_week(json.loads(export.read_text()),batch[25:])
    y=np.array([row['y'] for row in batch[25:]])
    assert np.isclose(np.mean((y-p)**2),report['engagement']['brier'])
