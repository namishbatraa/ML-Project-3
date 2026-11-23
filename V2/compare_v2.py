"""Compare the submitted v1 rule and grouped out-of-fold v2 on shared queries."""
from wildlife import *
from combine import prepare
from improve_v2 import simulated_split,score_predictions
import json

tr,te,f,x=load();settings=json.loads((ROOT/'selected_model.json').read_text());report=[]
for sp in ['hyena','leopard']:
    prepared=prepare(sp,f);idx,inv,raw,white,graph,sift,_=prepared;c=settings[sp]
    base=white*(1-c['mix'])+graph*c['mix']+c['sift_weight']*np.log1p(np.maximum(np.maximum(sift[:,:,4],sift[:,:,5])-5,0))
    oof=dict(np.load(ROOT/f'v2_cache/{sp}_oof.npz'))
    offset=0
    for seed in [42,2026,123]:
        d=dict(np.load(ROOT/f'v2_cache/{sp}_{seed}.npz'));length=len(d['y']);p=oof['probability'][offset:offset+length];offset+=length
        g,q=simulated_split(tr,seed);g=g[f.iloc[g].species.to_numpy()==sp];q=q[f.iloc[q].species.to_numpy()==sp]
        ids,simple=identity_scores(base[np.ix_(inv[q],inv[g])],g,f)
        old=np.load(ROOT/f'validation_scores_{sp}_{seed}.npz');lookup=dict(zip(old['queries'],range(len(old['queries']))));assert np.array_equal(ids,old['identities'])
        learned=old['scores'][[lookup[i] for i in q]];logit=np.log(np.clip(learned,1e-4,1-1e-4)/np.clip(1-learned,1e-4,1))
        v1,_=evaluate(simple+c['blend']*logit,ids,f.iloc[q].identity.to_numpy(),[c['threshold']]);v2,_=score_predictions(d,p)
        report.append(dict(species=sp,seed=seed,queries=len(q),submitted_v1_map=v1[0],v2_grouped_map=float(v2.mean())))
    del prepared,base,sift,raw,white,graph
df=pd.DataFrame(report);df.to_csv(ROOT/'v2_comparison.csv',index=False);print(df.to_string(index=False))
print('Pooled v1',np.average(df.submitted_v1_map,weights=df.queries),'v2',np.average(df.v2_grouped_map,weights=df.queries))
