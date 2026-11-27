"""Gallery-trained linear metric and identity-grouped confidence stacking."""
from wildlife import *
from combine import prepare
from scipy.linalg import eigh
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
import argparse,json

def simulated_split(tr, seed, unseen=.15):
    rng=np.random.default_rng(seed);g=[];q=[]
    for sp,part in tr.groupby('species'):
        ids=part.identity.unique().copy();rng.shuffle(ids);unknown=set(ids[:round(unseen*len(ids))])
        for identity,group in part.groupby('identity'):
            ix=group.index.to_numpy().copy();rng.shuffle(ix)
            if identity in unknown:
                # Evaluate a subsample of each withheld identity so prolific
                # unknown identities do not dominate the query metric.
                q.extend(ix[:max(1,round(.35*len(ix)))])
            else:
                n=max(1,round(.25*len(ix))) if len(ix)>1 else 0
                q.extend(ix[:n]);g.extend(ix[n:])
    return np.array(g),np.array(q)

def candidates(g,q,f,x,prepared,extra=None):
    idx,inv,raw,white,graph,sift,_=prepared
    gl,ql=inv[g],inv[q];labels=f.iloc[g].identity.to_numpy();ids=np.unique(labels)
    # Supervised linear Mahalanobis metric: regularized within-class covariance.
    a=normalize(x[g]);b=normalize(x[q]);mean=a.mean(axis=0);res=a.copy()
    for identity in ids:
        mask=labels==identity;res[mask]-=a[mask].mean(axis=0)
    eig,u=eigh(res.T@res/len(a));eig=np.maximum(eig,0);w=(eig+eig.mean())**(-.5)
    metric=normalize(((b-mean)@u)*w)@normalize(((a-mean)@u)*w).T
    r=raw[np.ix_(ql,gl)];wh=white[np.ix_(ql,gl)];gr=graph[np.ix_(ql,gl)]
    si=np.log1p(np.maximum(np.maximum(sift[ql[:,None],gl[None,:],4],sift[ql[:,None],gl[None,:],5])-5,0))
    sp=f.iloc[g[0]].species;mix,sw=(.6,.02) if sp=='hyena' else (.2,.05)
    base=wh*(1-mix)+mix*gr+sw*si
    gv=f.iloc[g].viewpoint.fillna('missing').to_numpy();qv=f.iloc[q].viewpoint.fillna('missing').to_numpy()
    stacks=[];counts=[];viewcounts=[]
    for identity in ids:
        mask=labels==identity;bm=base[:,mask];ordered=np.sort(bm,axis=1)[:,::-1]
        same=gv[mask][None,:]==qv[:,None]
        stacks.append(np.column_stack([bm.max(axis=1),ordered[:,:2].mean(axis=1),ordered[:,:3].mean(axis=1),
            r[:,mask].max(axis=1),wh[:,mask].max(axis=1),gr[:,mask].max(axis=1),si[:,mask].max(axis=1),
            metric[:,mask].max(axis=1),np.where(same,bm,-1).max(axis=1),
            np.sum(normalize(x[g[mask]]).mean(axis=0)*normalize(x[q]),axis=1)]))
        counts.append(mask.sum());viewcounts.append(same.sum(axis=1))
    values=np.stack(stacks,axis=1).astype(np.float32);counts=np.array(counts);viewcounts=np.stack(viewcounts,axis=1)
    # Query-level confidence includes the strongest several identities from
    # independent similarities, plus their separation.
    summary=[]
    for col in [0,3,4,5,6,7]:
        s=np.sort(values[:,:,col],axis=1)[:,::-1]
        summary.extend([s[:,0],s[:,1],s[:,0]-s[:,1],s[:,4]])
    summary=np.column_stack(summary)
    rows=[];names=[];groups=[];targets=[];queryrows=[]
    truth=f.iloc[q].identity.to_numpy();known=np.isin(truth,ids)
    ranking=np.argsort(-values[:,:,0],axis=1);metricranking=np.argsort(-values[:,:,7],axis=1)
    for k,qi in enumerate(q):
        cand=list(dict.fromkeys([*ranking[k,:8],*metricranking[k,:4]]))
        if extra is not None:
            cand=list(dict.fromkeys(cand+[int(j) for col in range(extra.shape[2]) for j in np.argsort(-extra[k,:,col])[:3]]))
        for j in cand+[-1]:
            unknown=j==-1
            v=np.zeros(values.shape[2]+4,dtype=np.float32) if unknown else np.r_[values[k,j],np.log1p(counts[j]),np.log1p(viewcounts[k,j]),np.where(ranking[k]==j)[0][0],np.where(metricranking[k]==j)[0][0]]
            row=np.r_[v,unknown,summary[k],(0 if unknown else values[k,j,0])-summary[k,0],(0 if unknown else values[k,j,7])-summary[k,20]]
            if extra is not None:
                features=[]
                for col in range(extra.shape[2]):
                    ev=extra[k,:,col];top=np.sort(ev)[::-1]
                    candidate=0 if unknown else ev[j]
                    features.extend([candidate,top[0],top[1],top[0]-top[1],candidate-top[0]])
                row=np.r_[row,features]
            rows.append(row);names.append('new_individual' if unknown else ids[j]);groups.append(str(truth[k]));queryrows.append(qi)
            targets.append((unknown and not known[k]) or (not unknown and ids[j]==truth[k]))
    return dict(X=np.array(rows,np.float32),names=np.array(names,dtype=str),groups=np.array(groups,dtype=str),y=np.array(targets,dtype=np.int8),query=np.array(queryrows))

def model():
    return HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.06,l2_regularization=20,random_state=761)

def score_predictions(d,p):
    ap=[];rows=[]
    # Query IDs repeat across simulations, so each group is a contiguous block.
    bounds=np.r_[0,np.flatnonzero(d['query'][1:]!=d['query'][:-1])+1,len(p)]
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        order=np.argsort(-p[lo:hi])[:5];ap.append(np.sum(d['y'][lo:hi][order]/np.arange(1,len(order)+1)))
        rows.append((int(d['query'][lo]),' '.join(d['names'][lo:hi][order])))
    return np.array(ap),rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');args=parser.parse_args()
    tr,te,f,x=load();folder=ROOT/'v2_cache';folder.mkdir(exist_ok=True)
    if args.build:
        for sp in ['hyena','leopard']:
            prepared=prepare(sp,f)
            for seed,unknown in [(42,.15),(2026,.15),(123,.15),(761,.05),(191,.3),(321,.1),(515,.2),(917,.15),(8881,.15)]:
                path=folder/f'{sp}_{seed}.npz'
                if path.exists():continue
                g,q=simulated_split(tr,seed,unknown);g=g[f.iloc[g].species.to_numpy()==sp];q=q[f.iloc[q].species.to_numpy()==sp]
                d=candidates(g,q,f,x,prepared);np.savez_compressed(path,**d);print('Cached',sp,seed,len(q),flush=True)
            path=folder/f'{sp}_test.npz'
            if not path.exists():
                g=np.flatnonzero(f.species.to_numpy()[:len(tr)]==sp);q=np.flatnonzero(f.species.to_numpy()[len(tr):]==sp)+len(tr)
                np.savez_compressed(path,**candidates(g,q,f,x,prepared));print('Cached',sp,'test',flush=True)
            del prepared
    report={};out={}
    for sp in ['hyena','leopard']:
        paths=[folder/f'{sp}_{seed}.npz' for seed in [42,2026,123,761,191,321,515,917]]
        parts=[dict(np.load(path)) for path in paths];d={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        p=np.zeros(len(d['y']))
        for fold,(train,val) in enumerate(GroupKFold(4).split(d['X'],d['y'],d['groups'])):
            m=model();m.fit(d['X'][train],d['y'][train]);p[val]=m.predict_proba(d['X'][val])[:,1];print(sp,'fold',fold,flush=True)
        ap,_=score_predictions(d,p)
        # Compare the original fixed threshold rule on identical candidates.
        threshold=.27 if sp=='hyena' else .32
        baseline=d['X'][:,0].copy();baseline[d['names']=='new_individual']=threshold
        old,_=score_predictions(d,baseline)
        m=model();m.fit(d['X'],d['y'])
        hold=dict(np.load(folder/f'{sp}_8881.npz'));hp=m.predict_proba(hold['X'])[:,1];ha,_=score_predictions(hold,hp)
        hb=hold['X'][:,0].copy();hb[hold['names']=='new_individual']=threshold;hoa,_=score_predictions(hold,hb)
        test=dict(np.load(folder/f'{sp}_test.npz'));tp=m.predict_proba(test['X'])[:,1];_,rows=score_predictions(test,tp)
        for qi,pred in rows:out[f.iloc[qi].id]=pred
        report[sp]=dict(grouped_map=float(ap.mean()),baseline_map=float(old.mean()),queries=len(ap),holdout_map=float(ha.mean()),holdout_baseline=float(hoa.mean()),holdout_queries=len(ha))
        np.savez_compressed(folder/f'{sp}_oof.npz',probability=p,**d)
        np.savez_compressed(folder/f'{sp}_test_predictions.npz',probability=tp,**test)
        print(report[sp],flush=True)
    sub=te[['id']].copy();sub['predictions']=sub.id.map(out);assert sub.predictions.notna().all()
    sm=tr.set_index('identity').species.to_dict()
    for pred,sp in zip(sub.predictions,te.species):
        labels=pred.split();assert len(labels)==5 and len(set(labels))==5;assert all(y=='new_individual' or sm[y]==sp for y in labels)
    sub.to_csv(ROOT/'submission_v2.csv',index=False)
    (ROOT/'v2_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
