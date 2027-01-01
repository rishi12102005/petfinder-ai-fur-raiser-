import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from track2_full_pipeline import load_partner_csv_bundle
from recalibrate_and_monitor import evaluate_recalibration
from run_track2_real_validation import _build_records_from_table


def test_post_cutoff_events_do_not_change_frozen_features():
    table = pd.DataFrame(dict(
        animal_id=list('abcdef'), rescuer='x', species=1, breed='mix', age_months=4,
        is_altered=0, is_black=0, has_name=1, weight_kg=5, intake_cond='normal', intake_type='stray',
        out_type_u='ADOPTION', in_dt=pd.to_datetime(
            ['2024-01-01','2024-02-01','2024-03-01','2024-04-01','2024-12-29','2025-01-10'],utc=True)))
    table['out_dt']=table.in_dt+pd.to_timedelta([2,60,3,55,6,20],unit='D')
    cutoff='2025-01-01T00:00:00Z'
    before,_=_build_records_from_table(table,cutoff)
    table.loc[4,'out_dt']+=pd.Timedelta(days=60)
    after,_=_build_records_from_table(table,cutoff)
    for x,y in zip(before,after):
        for field in ('breed_prior_logit','frozen_day0_prob'):
            assert x[field]==y[field]


def test_event_window_and_verification(tmp_path):
    kit=ROOT/'docs/partner_pilot'
    path=tmp_path/'events.csv'
    d0=kit/'DAY0_LISTING_TEMPLATE.csv'
    d30=kit/'DAY30_OUTCOMES_TEMPLATE.csv'
    start=pd.Timestamp(pd.read_csv(d0).published.iloc[0])
    events=pd.DataFrame(dict(PetID='PILOT-MY-0001',event_id=list('abcd'),
        at=[(start+pd.Timedelta(days=i)).isoformat() for i in [-1,0,2,7]],
        verified=[True,True,False,True],kind='visit',visitor='a'))
    events.to_csv(path,index=False)
    assert load_partner_csv_bundle(d0,path,d30)[0]['views_7d']==1
    events.loc[1,'event_id']='a'
    events.to_csv(path,index=False)
    with pytest.raises(ValueError,match='duplicate event'):
        load_partner_csv_bundle(d0,path,d30)


def test_calibration_selection_does_not_use_final_outcomes():
    p=np.linspace(.05,.95,60)
    y=(p>.5).astype(int)
    for final in [y,1-y]:
        assert evaluate_recalibration(y,p,p_eval=p,y_eval=final)['selected']=='temperature'
