"""Select one validated probability ensemble; emit one recommended submission."""
from wildlife import *
from improve_v2 import score_predictions
import json

def align(source,target):
    # Query blocks repeat across simulations; align blocks, not image IDs alone.
    sb=np.r_[0,np.flatnonzero(source['query'][1:]!=source['query'][:-1])+1,len(source['query'])]
    tb=np.r_[0,np.flatnonzero(target['query'][1:]!=target['query'][:-1])+1,len(target['query'])]
    assert len(sb)==len(tb);out=np.zeros(len(target['query']),np.float32)
    for sl,sh,tl,th in zip(sb[:-1],sb[1:],tb[:-1],tb[1:]):
        assert source['query'][sl]==target['query'][tl]
        p=source['probability'][sl:sh];p=p/max(p.sum(),1e-12)
        lookup=dict(zip(source['names'][sl:sh],p));out[tl:th]=[lookup.get(n,0) for n in target['names'][tl:th]]
    return out

def load_scores(sp,version,kind):
    folder=ROOT/f'v{version}_cache'
    if kind=='oof':path=folder/f'{sp}_oof.npz'
    elif kind=='test':path=folder/f'{sp}_test_predictions.npz'
    elif version==4:path=folder/f'{sp}_isolated_predictions.npz'
    else:path=ROOT/f'v3_cache/{sp}_isolated_v{version}_predictions.npz'
    return dict(np.load(path))

tr,te,f,x=load();reports={};predictions={}
for sp in ['hyena','leopard']:
    target=load_scores(sp,4,'oof');audit=load_scores(sp,4,'audit');test=load_scores(sp,4,'test')
    oo=[align(load_scores(sp,v,'oof'),target) for v in [2,3,4]]
    aa=[align(load_scores(sp,v,'audit'),audit) for v in [2,3,4]]
    tt=[align(load_scores(sp,v,'test'),test) for v in [2,3,4]]
    reference=score_predictions(audit,aa[0])[0].mean();records=[]
    for w2 in [0,.25,.5,.75,1]:
        for w3 in [0,.25,.5,.75,1]:
            w4=1-w2-w3
            if w4<0:continue
            weights=[w2,w3,w4];p=sum(w*v for w,v in zip(weights,oo));a=sum(w*v for w,v in zip(weights,aa))
            ap,_=score_predictions(target,p);ipa,_=score_predictions(audit,a)
            records.append(dict(weights=weights,grouped_map=float(ap.mean()),isolated_map=float(ipa.mean())))
    eligible=[r for r in records if r['isolated_map']>=reference-.001]
    best=max(eligible,key=lambda r:r['grouped_map'])
    scores=sum(w*v for w,v in zip(best['weights'],tt));_,rows=score_predictions(test,scores)
    for qi,pred in rows:predictions[f.iloc[qi].id]=pred
    reports[sp]=dict(selected=best,comparisons=records,grouped_queries=len(score_predictions(target,oo[0])[0]),isolated_queries=len(score_predictions(audit,aa[0])[0]))
    print(sp,best,flush=True)
out=te[['id']].copy();out['predictions']=out.id.map(predictions)
assert out.id.equals(te.id) and out.id.is_unique and out.predictions.notna().all()
sm=tr.set_index('identity').species.to_dict()
for pred,sp in zip(out.predictions,te.species):
    labels=pred.split();assert len(labels)==5 and len(set(labels))==5;assert all(y=='new_individual' or sm[y]==sp for y in labels)
out.to_csv(ROOT/'submission_best.csv',index=False);(ROOT/'best_model_selection.json').write_text(json.dumps(reports,indent=2)+'\n')
print('Validated',len(out),'test rows. Saved submission_best.csv',flush=True)
