"""Compare a richer classical ranker with V2 using identity-grouped folds."""
from improve_v2 import score_predictions
from wildlife import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
import json

def richer():
    return HistGradientBoostingClassifier(max_iter=350,max_leaf_nodes=31,min_samples_leaf=60,learning_rate=.045,l2_regularization=15,random_state=761)

tr,te,f,x=load();out={};report={};folder=ROOT/'v2_cache'
for sp in ['hyena','leopard']:
    d=dict(np.load(folder/f'{sp}_oof.npz'));old=d.pop('probability');p=np.zeros(len(old))
    for fold,(g,q) in enumerate(GroupKFold(4).split(d['X'],d['y'],d['groups'])):
        m=richer();m.fit(d['X'][g],d['y'][g]);p[q]=m.predict_proba(d['X'][q])[:,1];print(sp,'richer fold',fold,flush=True)
    records=[]
    for w in [0,.25,.5,.75,1]:
        ap,_=score_predictions(d,(1-w)*old+w*p);records.append((float(ap.mean()),w))
    best,w=max(records);print(sp,'comparisons',records,'chosen',w,flush=True)
    test=dict(np.load(folder/f'{sp}_test_predictions.npz'));prior=test.pop('probability')
    if w:
        m=richer();m.fit(d['X'],d['y']);prior=(1-w)*prior+w*m.predict_proba(test['X'])[:,1]
    _,rows=score_predictions(test,prior)
    for qi,pred in rows:out[f.iloc[qi].id]=pred
    np.savez_compressed(folder/f'{sp}_tuned_oof.npz',probability=(1-w)*old+w*p,**d)
    report[sp]=dict(grouped_map=best,richer_weight=w,comparisons=records)
sub=te[['id']].copy();sub['predictions']=sub.id.map(out);assert sub.predictions.notna().all()
sm=tr.set_index('identity').species.to_dict()
for pred,sp in zip(sub.predictions,te.species):
    labels=pred.split();assert len(labels)==5 and len(set(labels))==5;assert all(y=='new_individual' or sm[y]==sp for y in labels)
sub.to_csv(ROOT/'submission_v2_tuned.csv',index=False);(ROOT/'v2_tuning.json').write_text(json.dumps(report,indent=2)+'\n')
