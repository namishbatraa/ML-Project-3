"""Graph label diffusion and linear/polynomial kernel ridge stacking."""
from wildlife import *
from improve_v2 import simulated_split,candidates,score_predictions,model
from combine import prepare
from scipy.sparse import csr_matrix,diags
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import GroupKFold
import argparse,json

SEEDS=[(42,.15),(2026,.15),(123,.15),(761,.05),(191,.3),(321,.1),(515,.2),(917,.15)]

def transition(white,k=20):
    n=len(white);sim=white.copy();np.fill_diagonal(sim,-10)
    nn=np.argpartition(-sim,k,axis=1)[:,:k]
    weights=np.exp(np.clip((np.take_along_axis(sim,nn,axis=1)-1)*15,-40,0))
    w=csr_matrix((weights.ravel(),(np.repeat(np.arange(n),k),nn.ravel())),shape=(n,n))
    # Mutual edges suppress one-way attachments to common individuals.
    w=w.minimum(w.T).tocsr();degree=np.asarray(w.sum(axis=1)).ravel()
    return diags(1/np.sqrt(np.maximum(degree,1e-15)))@w@diags(1/np.sqrt(np.maximum(degree,1e-15)))

def extra_features(g,q,f,x,prepared,trans):
    idx,inv,raw,white,graph,sift,_=prepared;gl,ql=inv[g],inv[q]
    labels=f.iloc[g].identity.to_numpy();ids=np.unique(labels);lookup={i:k for k,i in enumerate(ids)}
    yy=np.zeros((len(g),len(ids)),np.float32);yy[np.arange(len(g)),[lookup[i] for i in labels]]=1
    seed=np.zeros((len(idx),len(ids)),np.float32);seed[gl]=yy
    channels=[]
    for alpha in [.7,.9,.97]:
        result=seed.copy()
        for _ in range(50):result=(1-alpha)*seed+alpha*(trans@result)
        channels.append(result[ql])
    a=normalize(x[g]);b=normalize(x[q]);mean=a.mean(axis=0);a=a-mean;b=b-mean
    # Kernel ridge in dual form. Kernels are fitted only on gallery labels.
    linear=a@a.T;cross=b@a.T
    for kernel,reg in [('linear',.1),('linear',1.),('poly',.1)]:
        if kernel=='poly':kk=(1+linear)**2;kt=(1+cross)**2
        else:kk=linear.copy();kt=cross
        kk.flat[::len(kk)+1]+=reg
        coef=cho_solve(cho_factor(kk,check_finite=False),yy,check_finite=False)
        channels.append(kt@coef)
    return np.stack(channels,axis=2).astype(np.float32)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');args=parser.parse_args()
    tr,te,f,x=load();folder=ROOT/'v3_cache';folder.mkdir(exist_ok=True)
    if args.build:
        for sp in ['hyena','leopard']:
            prepared=prepare(sp,f);trans=transition(prepared[3])
            for seed,unseen in SEEDS+[(8881,.15)]:
                path=folder/f'{sp}_{seed}.npz'
                if path.exists():continue
                g,q=simulated_split(tr,seed,unseen);g=g[f.iloc[g].species.to_numpy()==sp];q=q[f.iloc[q].species.to_numpy()==sp]
                extra=extra_features(g,q,f,x,prepared,trans)
                d=candidates(g,q,f,x,prepared,extra=extra);np.savez_compressed(path,**d)
                print('V3 cached',sp,seed,len(q),flush=True)
            path=folder/f'{sp}_test.npz'
            if not path.exists():
                g=np.flatnonzero(f.species.to_numpy()[:len(tr)]==sp);q=np.flatnonzero(f.species.to_numpy()[len(tr):]==sp)+len(tr)
                extra=extra_features(g,q,f,x,prepared,trans);np.savez_compressed(path,**candidates(g,q,f,x,prepared,extra=extra))
                print('V3 cached',sp,'test',flush=True)
            del prepared,trans
    report={};out={}
    for sp in ['hyena','leopard']:
        parts=[dict(np.load(folder/f'{sp}_{seed}.npz')) for seed,_ in SEEDS];d={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        p=np.zeros(len(d['y']))
        for fold,(g,q) in enumerate(GroupKFold(4).split(d['X'],d['y'],d['groups'])):
            m=model();m.fit(d['X'][g],d['y'][g]);p[q]=m.predict_proba(d['X'][q])[:,1];print('V3',sp,'fold',fold,flush=True)
        ap,_=score_predictions(d,p);np.savez_compressed(folder/f'{sp}_oof.npz',probability=p,**d)
        m=model();m.fit(d['X'],d['y'])
        test=dict(np.load(folder/f'{sp}_test.npz'));tp=m.predict_proba(test['X'])[:,1];np.savez_compressed(folder/f'{sp}_test_predictions.npz',probability=tp,**test)
        hold=dict(np.load(folder/f'{sp}_8881.npz'));ha,_=score_predictions(hold,m.predict_proba(hold['X'])[:,1])
        _,rows=score_predictions(test,tp)
        for qi,pred in rows:out[f.iloc[qi].id]=pred
        report[sp]=dict(grouped_map=float(ap.mean()),queries=len(ap),additional_simulation_map=float(ha.mean()))
        print('V3 results',sp,report[sp],flush=True)
    sub=te[['id']].copy();sub['predictions']=sub.id.map(out);assert sub.predictions.notna().all()
    sm=tr.set_index('identity').species.to_dict()
    for pred,sp in zip(sub.predictions,te.species):
        labels=pred.split();assert len(labels)==5 and len(set(labels))==5;assert all(y=='new_individual' or sm[y]==sp for y in labels)
    sub.to_csv(ROOT/'submission_v3_candidate.csv',index=False);(ROOT/'v3_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
