"""Paired V6/V7 regression diagnosis. No threshold selection."""
from tools.v6_train import out,base,pd,np
from tools.all123_features import build_rich_tabular,corrected_listing_features
from sklearn.metrics import roc_auc_score


def run():
    z,b=[np.load(p/"nested_rank_fixed.npz") for p in [out,out.parent/"v7"]]
    for k in ("ids","folds"):
        np.testing.assert_array_equal(z[k],b[k])
    df=pd.read_csv(base/"tables/adoption_train.csv").set_index("PetID").loc[z["ids"]]
    for col in ("Name","Description"):
        df[col]=df[col].fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
    old,new=build_rich_tabular(df),corrected_listing_features(df)
    change=old.is_purebred.ne(new.single_named_breed)
    for k in ("has_contact","has_medical","Breed2","is_mixed_breed"):
        change |= old[k].ne(new[k])
    speed=df.AdoptionSpeed.to_numpy()
    y=speed>=3
    p,q=z["p"],b["p"]
    flip=(p>=.5)!=(q>=.5)
    print("flips within 5pp",sum(flip&(abs(p-.5)<=.05)),flip.sum())
    print("slice n positives tp6 tp7 fp6 fp7 auc6 auc7")
    for name,mask in [("all",y|~y),("changed",change),("other",~change),
                      ("boundary",np.isin(speed,[2,3])),("outside",~np.isin(speed,[2,3])),
                      ("cat",df.Type==2),("dog",df.Type==1),
                      *[(f"fold{i}",z["folds"]==i) for i in range(1,5)]]:
        m=np.asarray(mask)
        print(name,m.sum(),y[m].sum(),*[int(((s>=.5)&m&lab).sum()) for lab in (y,~y) for s in (p,q)],
              *[round(roc_auc_score(y[m],s[m]),5) for s in (p,q)])
    print("probability means",y.mean(),p.mean(),q.mean())
    k=np.load(out.parent/"v7/paw.npz")
    labels=pd.read_csv(base/"tables/pawpularity_train.csv").set_index("Id").loc[k["test_ids"]].Pawpularity.to_numpy()
    pred=k["p"]
    errors=(pred-labels)**2
    print("photo n, mean prediction, mean label, squared error share")
    for m in [labels>=70,labels<=30,pred>=np.quantile(pred,.9),pred<=np.quantile(pred,.1)]:
        print(m.sum(),pred[m].mean(),labels[m].mean(),errors[m].sum()/errors.sum())
    print("slope",np.polyfit(pred,labels,1))

if __name__=="__main__":
    run()
