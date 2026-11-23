"""Compare V2/V3 with unused withheld sightings removed from graph topology."""
from wildlife import *
from improve_v2 import simulated_split,candidates,model,score_predictions
from improve_v3 import extra_features,transition,SEEDS
from graph_experiment import jaccard
from combine import prepare
from sklearn.model_selection import GroupKFold
from scipy.sparse import csr_matrix
import json

tr,te,f,x=load();report={}
for sp in ['hyena','leopard']:
    path=ROOT/f'v3_cache/{sp}_isolated.npz';v2path=ROOT/f'v3_cache/{sp}_isolated_v2.npz'
    if not path.exists():
        prepared=prepare(sp,f);idx,inv,raw,white,graph,sift,features=prepared
        g,q=simulated_split(tr,6300,.15);g=g[f.iloc[g].species.to_numpy()==sp];q=q[f.iloc[q].species.to_numpy()==sp]
        pool=np.r_[inv[g],inv[q]];subset=white[np.ix_(pool,pool)]
        jac=jaccard(subset,20,3);isolated=np.zeros_like(graph);isolated[np.ix_(pool,pool)]=jac
        subsettrans=transition(subset).tocoo();trans=csr_matrix((subsettrans.data,(pool[subsettrans.row],pool[subsettrans.col])),shape=white.shape)
        prepared=(idx,inv,raw,white,isolated,sift,features)
        extra=extra_features(g,q,f,x,prepared,trans)
        np.savez_compressed(path,**candidates(g,q,f,x,prepared,extra=extra))
        np.savez_compressed(v2path,**candidates(g,q,f,x,prepared))
        del prepared,raw,white,graph,sift,isolated,subset,jac
        print('Isolated cache',sp,flush=True)
    speciesreport={}
    for version,valpath in [('v2',v2path),('v3',path)]:
        d=dict(np.load(valpath));parts=[dict(np.load(ROOT/f'{version}_cache/{sp}_{seed}.npz')) for seed,_ in SEEDS]
        train={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};p=np.zeros(len(d['y']))
        for fold,(_,val) in enumerate(GroupKFold(4).split(d['X'],d['y'],d['groups'])):
            excluded=np.unique(d['groups'][val]);keep=~np.isin(train['groups'],excluded)
            m=model();m.fit(train['X'][keep],train['y'][keep]);p[val]=m.predict_proba(d['X'][val])[:,1]
            print('Isolated',sp,version,'fold',fold,flush=True)
        ap,_=score_predictions(d,p);speciesreport[version]=dict(map=float(ap.mean()),queries=len(ap))
        np.savez_compressed(ROOT/f'v3_cache/{sp}_isolated_{version}_predictions.npz',probability=p,**d)
    report[sp]=speciesreport;print('Isolated results',sp,speciesreport,flush=True)
(ROOT/'v3_isolated_audit.json').write_text(json.dumps(report,indent=2)+'\n')
