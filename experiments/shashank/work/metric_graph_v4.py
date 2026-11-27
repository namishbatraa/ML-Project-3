"""Gallery-supervised linear metric topology; augment V3's fixed candidates."""
from wildlife import *
from improve_v2 import simulated_split,score_predictions,model
from improve_v3 import SEEDS,transition
from graph_experiment import jaccard
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold
import argparse,json

def augment(sp,seed,tr,f,x):
    if seed=='test':
        g=np.flatnonzero(f.species.to_numpy()[:len(tr)]==sp);q=np.flatnonzero(f.species.to_numpy()[len(tr):]==sp)+len(tr)
    else:
        unseen=dict(SEEDS+[(8881,.15),(6300,.15)])[seed];g,q=simulated_split(tr,seed,unseen)
        g=g[f.iloc[g].species.to_numpy()==sp];q=q[f.iloc[q].species.to_numpy()==sp]
    name='isolated' if seed==6300 else seed
    d=dict(np.load(ROOT/f'v3_cache/{sp}_{name}.npz'))
    idx=np.flatnonzero(f.species.to_numpy()==sp) if seed!=6300 else np.r_[g,q]
    return append_metric_graph(d,idx,g,q,f,x)

def append_metric_graph(d,idx,g,q,f,x):
    inv=np.full(len(f),-1);inv[idx]=np.arange(len(idx));gl,ql=inv[g],inv[q]
    a=normalize(x[g]);mean=a.mean(axis=0);labels=f.iloc[g].identity.to_numpy();ids=np.unique(labels);res=a.copy()
    for identity in ids:
        mask=labels==identity;res[mask]-=a[mask].mean(axis=0)
    eig,u=eigh(res.T@res/len(a));eig=np.maximum(eig,0)
    z=normalize(((normalize(x[idx])-mean)@u)*(eig+eig.mean())**(-.5))
    sim=z@z.T;jac=jaccard(sim,20,3)
    channel=np.stack([jac[np.ix_(ql,gl[labels==i])].max(axis=1) for i in ids],axis=1)
    trans=transition(sim);yy=np.zeros((len(idx),len(ids)),np.float32);lookup={i:k for k,i in enumerate(ids)}
    yy[gl,[lookup[i] for i in labels]]=1;channels=[channel]
    for alpha in [.8,.95]:
        result=yy.copy()
        for _ in range(50):result=(1-alpha)*yy+alpha*(trans@result)
        channels.append(result[ql])
    qlookup={qi:k for k,qi in enumerate(q)};features=[]
    for qi,identity in zip(d['query'],d['names']):
        k=qlookup[qi];j=lookup.get(identity);row=[]
        for channel in channels:
            ev=channel[k];top=np.sort(ev)[::-1];v=0 if j is None else ev[j]
            row.extend([v,top[0],top[1],top[0]-top[1],v-top[0]])
        features.append(row)
    d['X']=np.column_stack([d['X'],np.array(features,np.float32)])
    return d

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');args=parser.parse_args()
    tr,te,f,x=load();folder=ROOT/'v4_cache';folder.mkdir(exist_ok=True)
    if args.build:
        for sp in ['hyena','leopard']:
            for seed in [s for s,_ in SEEDS]+[8881,6300,'test']:
                path=folder/f'{sp}_{seed}.npz'
                if path.exists():continue
                np.savez_compressed(path,**augment(sp,seed,tr,f,x));print('V4 cache',sp,seed,flush=True)
    report={};out={}
    for sp in ['hyena','leopard']:
        completed=[folder/f'{sp}_{suffix}.npz' for suffix in ['oof','isolated_predictions','test_predictions']]
        if all(path.exists() for path in completed):
            cached,isolated,test=[dict(np.load(path)) for path in completed]
            ap,_=score_predictions(cached,cached['probability']);ia,_=score_predictions(isolated,isolated['probability'])
            _,rows=score_predictions(test,test['probability'])
            for qi,pred in rows:out[f.iloc[qi].id]=pred
            report[sp]=dict(grouped_map=float(ap.mean()),queries=len(ap),isolated_map=float(ia.mean()),isolated_queries=len(ia))
            print('Resumed completed V4 results',sp,report[sp],flush=True)
            continue
        parts=[dict(np.load(folder/f'{sp}_{seed}.npz')) for seed,_ in SEEDS];d={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};p=np.zeros(len(d['y']))
        for fold,(g,q) in enumerate(GroupKFold(4).split(d['X'],d['y'],d['groups'])):
            m=model();m.fit(d['X'][g],d['y'][g]);p[q]=m.predict_proba(d['X'][q])[:,1];print('V4',sp,'fold',fold,flush=True)
        ap,_=score_predictions(d,p);np.savez_compressed(folder/f'{sp}_oof.npz',probability=p,**d)
        isolated=dict(np.load(folder/f'{sp}_6300.npz'));ip=np.zeros(len(isolated['y']))
        for fold,(_,q) in enumerate(GroupKFold(4).split(isolated['X'],isolated['y'],isolated['groups'])):
            keep=~np.isin(d['groups'],np.unique(isolated['groups'][q]));m=model();m.fit(d['X'][keep],d['y'][keep]);ip[q]=m.predict_proba(isolated['X'][q])[:,1]
        ia,_=score_predictions(isolated,ip);np.savez_compressed(folder/f'{sp}_isolated_predictions.npz',probability=ip,**isolated)
        m=model();m.fit(d['X'],d['y']);test=dict(np.load(folder/f'{sp}_test.npz'));tp=m.predict_proba(test['X'])[:,1]
        np.savez_compressed(folder/f'{sp}_test_predictions.npz',probability=tp,**test);_,rows=score_predictions(test,tp)
        for qi,pred in rows:out[f.iloc[qi].id]=pred
        report[sp]=dict(grouped_map=float(ap.mean()),queries=len(ap),isolated_map=float(ia.mean()),isolated_queries=len(ia))
        print('V4 results',sp,report[sp],flush=True)
    sub=te[['id']].copy();sub['predictions']=sub.id.map(out);assert sub.predictions.notna().all()
    sub.to_csv(ROOT/'submission_v4_candidate.csv',index=False);(ROOT/'v4_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
