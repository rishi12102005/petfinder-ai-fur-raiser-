import json
from datetime import datetime, timezone
import pytest
from tools.prospective import freeze, followup, DAY, evaluate

START=datetime(2025,1,1,tzinfo=timezone.utc)


def at(days):
    return (START+days*DAY).isoformat()


def record():
    return dict(PetID='test',RescuerID='example',published=at(0),frozen=at(.1),model='test',score=.6)


def outcome(status,day):
    return dict(PetID='test',status=status,observed=at(40),event_at=at(day))


@pytest.mark.parametrize('status,day,label', [('adopted',30,0),('adopted',31,1),
        ('withdrawn',28,None),('unknown',40,None),('active',40,1)])
def test_time(status,day,label):
    result=followup(record(),outcome(status,day),[],START+41*DAY)
    assert (None if result is None else result['y'])==label


def test_events(tmp_path,capsys):
    logs=[dict(PetID='test',kind='visit',at=at(i),event_id=str(i),visitor='a',verified=i!=3) for i in [1,2,3,7,10]]
    out=tmp_path/'features'
    evaluate([record()],[outcome('active',40)],logs,out)
    result=json.loads(out.read_text())
    assert result['visit']==2 and result['unique_visitors']==1
    assert json.loads(capsys.readouterr().out)['all']['n']==1
    with pytest.raises(ValueError):
        followup(record(),outcome('adopted',8),logs,START+41*DAY)
    with pytest.raises(ValueError):
        followup(record(),outcome('active',40),logs+logs,START+41*DAY)


def test_freeze(tmp_path):
    now=datetime.now(timezone.utc).isoformat()
    p=dict(Name='Demo',Description='Fixture',Age=24,Type=1,Breed1=20,Breed2=0,Gender=1,
           Color1=1,Color2=0,Color3=0,MaturitySize=2,FurLength=1,Vaccinated=1,
           Dewormed=1,Sterilized=1,Health=1,Quantity=1,Fee=0,State=41336,VideoAmt=0,PhotoAmt=1)
    listing=dict(PetID='fixture-pet',RescuerID='fixture-owner',published=now,snapshot=now,profile=p)
    dest=tmp_path/'snapshot'
    freeze([listing],dest)
    r=json.loads(dest.read_text())
    assert 0<=r['score']<=1 and 'profile' not in r
    with pytest.raises(ValueError):
        freeze([listing,listing],tmp_path/'duplicate')
    with pytest.raises(ValueError):
        freeze([dict(listing,profile=dict(p,AdoptionSpeed=0))],tmp_path/'bad')

def test_local_photo_artifacts(tmp_path):
    from tools.prospective import ROOT,photo_predictions
    from PIL import Image
    if not (ROOT/'data/review/v3_preview/models/encoder/head.json').exists():
        pytest.skip('Build the experimental preview first')
    with Image.open(ROOT/'app/assets/fictional-dog.webp') as image:
        image.convert('RGB').save(tmp_path/'sample-1.jpg')
    meta=[dict(PetID='sample'),dict(PetID='no-photo')]
    hashes=photo_predictions(tmp_path,meta,[{'PhotoAmt':1},{'PhotoAmt':0}],[.51,.52])
    assert len(hashes)==3
    assert meta[1]['release']==meta[1]['preview']==.52
    assert meta[0]['photo_state'] in ('used','unusual')
    assert 0<=meta[0]['release']<=1 and 0<=meta[0]['preview']<=1
