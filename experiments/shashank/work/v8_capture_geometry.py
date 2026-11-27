"""Measure whether absolute crop geometry improves on identical globally and spatially normalized matches."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from fresh_retrieval_challenge import fresh_catalog
from gallery_metric_modes import gallery_space
from identity_likelihood import viewpoint_groups
from local_match_audit import points_for
from sift_query_links import catalog_split
from v8_evaluation import SUBMITTED, check_official, paired, v7_reference
from v8_shadow_density import fold
from v8_sift_scenery import priors
from wildlife import ROOT, load, normalize

NEW='new_individual'
STRESS={'73991','8881','69761'}
QUANTILES=[.00,.05,.20,.50,.80,.95,1.]


def profile_one(xy):
    n=len(xy)
    if not n:
        return np.zeros(2),np.zeros((2,14)),np.zeros((2,80))
    near=np.unique(np.round(xy,1),axis=0)
    lo,hi=np.quantile(xy,[.01,.99],axis=0)
    normalized=np.clip((xy-lo)/np.maximum(hi-lo,1),0.,1.-1e-7)
    absolute=np.clip(xy/512.,0.,1.-1e-7)
    stats=[];hist=[]
    for z in (normalized,absolute):
        stats.append(np.quantile(z,QUANTILES,axis=0).T.ravel())
        b=(z*8).astype(int)
        grid=np.bincount(b[:,0]*8+b[:,1],minlength=64).reshape(8,8)/n
        hist.append(np.sqrt(np.r_[grid.sum(0),grid.sum(1),grid.ravel()]))
    return np.array([np.log1p(n),len(near)/n]), np.asarray(stats),np.asarray(hist)


def profiles(frame,ntr):
    file=ROOT/'v8_capture_profiles.npz'
    if file.exists():
        with np.load(file) as a:
            if np.array_equal(a['id'],frame.id.to_numpy()):
                return a['count'],a['qs'],a['h']
    features=[profile_one(points_for(name,i<ntr)) for i,name in enumerate(frame.id)]
    count,qs,h=[np.array(v,dtype=np.float32) for v in zip(*features)]
    np.savez_compressed(file,id=frame.id.to_numpy(str),count=count,qs=qs,h=h)
    return count,qs,h


def distances(qa, qb, ha, hb):
    absolute_diff=np.abs(qa-qb)
    quantile=absolute_diff.reshape(-1,2,7)
    hdist=(ha-hb)**2
    width_a=qa[:,6]-qa[:,0]
    height_a=qa[:,13]-qa[:,7]
    width_b=qb[:,6]-qb[:,0]
    height_b=qb[:,13]-qb[:,7]
    return np.column_stack([quantile.mean(2),quantile[:,:,0],quantile[:,:,-1],quantile[:,:,3],
                            hdist[:,:8].sum(1),hdist[:,8:16].sum(1),hdist[:,16:].sum(1),
                            np.abs(width_a-width_b),np.abs(height_a-height_b)])


def pair_features(images_i,images_j,plain,metric,views,cloud):
    count,qs,h=cloud
    ca,cb=count[images_i],count[images_j]
    control=np.column_stack([plain,metric,views[images_i]==views[images_j],ca,cb,np.abs(ca-cb),
                             distances(qs[images_i,0],qs[images_j,0],h[images_i,0],h[images_j,0])])
    extra=distances(qs[images_i,1],qs[images_j,1],h[images_i,1],h[images_j,1])
    return control.astype(np.float32),extra.astype(np.float32)


def top(mat,k):
    return np.argpartition(-mat,min(k,mat.shape[1])-1,axis=1)[:,:k]


def build_gallery(x,g,q,labels,views,cloud,orders):
    g_labels=labels[g];names,codes=np.unique(g_labels,return_inverse=True)
    gwhite,qwhite=gallery_space(x,g,q,codes)
    a,b=normalize(x[g]),normalize(x[q]);raw=a@a.T;white=gwhite@gwhite.T
    np.fill_diagonal(raw,-2.);np.fill_diagonal(white,-2.)
    # Gallery pseudoqueries and deployment retrieve candidates with identical two metrics.
    u=np.tile(np.arange(len(g))[:,None],(1,min(len(g),25)))
    pair=np.unique(np.vstack([np.c_[u.ravel(),top(mat,25).ravel()] for mat in (raw,white)]),axis=0)
    i,j=pair.T
    c,d=pair_features(g[i],g[j],raw[i,j],white[i,j],views,cloud)
    y=(codes[i]==codes[j]).astype(int)
    learners=[]
    for design in (c,np.column_stack([c,d])):
        model=HistGradientBoostingClassifier(max_iter=50,learning_rate=.08,max_leaf_nodes=8,
                                             min_samples_leaf=90,l2_regularization=5,early_stopping=False,
                                             random_state=72141).fit(design,y)
        learners.append(model)
    del raw,white
    raw=b@a.T;white=qwhite@gwhite.T
    groups={n:np.flatnonzero(g_labels==n) for n in names}
    rows=[]; js=[]; cls_ix=[]
    for r in range(len(q)):
        photos=np.unique(np.r_[top(raw[r:r+1],25)[0],top(white[r:r+1],25)[0]])
        if orders is not None:
            # Rescue top-ranked pipeline names with no exemplar in the retrieved neighbors.
            for name in orders[r]:
                if name==NEW:
                    continue
                group=groups[name]
                best=group[np.argsort(-(.55*white[r,group]+.45*raw[r,group]),kind='stable')[:5]]
                photos=np.union1d(photos,best)
        rows.extend([r]*len(photos));js.extend(photos);cls_ix.extend(codes[photos])
    r,j,classes=(np.array(v,int) for v in (rows,js,cls_ix))
    c,d=pair_features(q[r],g[j],raw[r,j],white[r,j],views,cloud)
    ident=[]
    for design,model in zip((c,np.column_stack([c,d])),learners):
        p=model.predict_proba(design)[:,1]
        score=np.zeros((len(q),len(names)),np.float32)
        np.maximum.at(score,(r,classes),p)
        ident.append(score)
    return names,ident


def fresh_test(tr,frame,x,views,cloud):
    out={}
    for sp in ('hyena','leopard'):
        g,q=fresh_catalog(tr,sp,20261207)
        names,scores=build_gallery(x,g,q,frame.identity.to_numpy(),views,cloud,None)
        truth=pd.Index(names).get_indexer(frame.identity.to_numpy()[q]);known=truth>=0;r=np.flatnonzero(known)
        ranks=[]; values={}
        for name,mat in zip(('normalized','absolute'),scores):
            order=np.argsort(-mat,axis=1,kind='stable')[:,:5]
            p=(order==truth[:,None])@(1/np.arange(1.,6.))
            # Identities outside the shortlist have tied zero masses and are absent.
            p[known&(mat[r if known.all() else np.arange(len(q)),truth.clip(min=0)]==0)]=0.
            ranks.append(p[r]);values[name]=dict(known_map=float(p[r].mean()),
                                      known_vs_new_auc=float(roc_auc_score(known,mat.max(1))))
        _,groups,cnt=np.unique(frame.identity.to_numpy()[q][known],return_inverse=True,return_counts=True)
        delta=ranks[1]-ranks[0]; draws=np.random.default_rng(155751).multinomial(len(cnt),np.ones(len(cnt))/len(cnt),4000)
        avg=(draws@np.bincount(groups,weights=delta))/(draws@cnt)
        values['paired']=dict(delta=float(delta.mean()),ci95=np.quantile(avg,[.025,.975]).tolist(),known=len(r))
        out[sp]=values; print('fresh',sp,values,flush=True)
    return out


def cases():
    tr,te,frame,x=load();ref=v7_reference();sub=pd.read_csv(SUBMITTED)
    base=ref['predictions'];test_orders=np.array(sub.predictions.str.split().tolist())
    views=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy());cloud=profiles(frame,len(tr))
    heads={k:priors(k) for k in ('official','oof')}
    fresh=fresh_test(tr,frame,x,views,cloud);(ROOT/'v8_capture_fresh.json').write_text(json.dumps(fresh,indent=2)+'\n')
    tables=[]
    for sp in ('hyena','leopard'):
        for seed in ['test',*np.unique(ref['split'][ref['sp']==sp]).tolist()]:
            if sp=='hyena' and seed==90131:
                continue
            g,q=catalog_split(tr,frame,sp,seed)
            if seed=='test':
                pos=q-len(tr); keys=te.id.to_numpy()[pos];order=test_orders[pos]
                identities=truths=np.full(len(q),'');qids=keys
            else:
                pos=np.flatnonzero((ref['sp']==sp)&(ref['split']==seed));assert np.array_equal(np.sort(q),np.sort(ref['qidx'][pos]))
                q=ref['qidx'][pos];keys=ref['qi'][pos];order=base[pos]
                identities=ref['identity'][pos];truths=ref['truth'][pos];qids=ref['qid'][pos]
            names,sc=build_gallery(x,g,q,frame.identity.to_numpy(),views,cloud,order)
            qp, pc=heads['official' if seed=='test' else 'oof']
            pnew=qp.reindex(keys).to_numpy()
            named_index=pd.Index(names)
            def probs(ranks):
                probs=pc.reindex(pd.MultiIndex.from_arrays([keys,ranks])).fillna(0).to_numpy()
                return np.where(ranks==NEW,pnew,probs)
            for rank in range(4):
                left,right=order[:,rank],order[:,rank+1]
                sl,sr=named_index.get_indexer(left),named_index.get_indexer(right)
                # Novelty receives a constant zero in both gallery-identity models.
                def score(matrix,ix):
                    return np.where(ix>=0,matrix[np.arange(len(q)),ix.clip(min=0)],0)
                lc,rc=score(sc[0],sl),score(sc[0],sr); lf,rf=score(sc[1],sl),score(sc[1],sr)
                pl,pr=probs(left),probs(right);leftnew=left==NEW;rightnew=right==NEW
                # Exposure for the novel/known duel is restricted to adjacent first and second.
                take=(~leftnew&~rightnew)|(rank==0)
                item=pd.DataFrame(dict(pos=pos,key=keys,qid=qids,group=identities,truth=truths,species=sp,
                                      seed=str(seed),fold=[fold(id_) for id_ in identities] if seed!='test' else -1,
                                      left=left,right=right,rank=rank,leftnew=leftnew.astype(float),rightnew=rightnew.astype(float),
                                      duel=np.where(leftnew|rightnew,'novel','named'),pn=pnew,
                                      odds=np.log((pr+.001)/(pl+.001)),pl=pl,pr=pr,lc=lc,rc=rc,d=rc-lc,
                                      qkp=cloud[0][q,0],duplicate=cloud[0][q,1],
                                      da=(rf-rc)-(lf-lc),leftadj=lf-lc,rightadj=rf-rc,
                                      extent_x=cloud[1][q,1,6]-cloud[1][q,1,0],
                                      extent_y=cloud[1][q,1,13]-cloud[1][q,1,7],
                                      m_x=cloud[1][q,1,3],m_y=cloud[1][q,1,10]))
                tables.append(item[take])
            print(sp,seed,'gallery models finished',flush=True)
    return pd.concat(tables,ignore_index=True),ref,sub


def run():
    rows,ref,sub=cases()
    raw=['rank','leftnew','rightnew','pn','odds','pl','pr','lc','rc','d','qkp','duplicate']
    new=['da','leftadj','rightadj','extent_x','extent_y','m_x','m_y']
    ps=[np.zeros(len(rows)),np.zeros(len(rows))]
    for (sp,seed,ofold,duel),test in rows.groupby(['species','seed','fold','duel']):
        allowed=(rows.species==sp)&~rows.seed.isin(STRESS|{'test',seed})&(rows.fold!=ofold)&(rows.duel==duel)
        allowed&=(rows.truth==rows.left)|(rows.truth==rows.right)
        fit=rows[allowed]
        _,inv,ct=np.unique(fit.qid,return_inverse=True,return_counts=True);weights=1/ct[inv]
        for i,cols in enumerate([raw,raw+new]):
            scale=StandardScaler().fit(fit[cols],sample_weight=weights)
            fit_x=scale.transform(fit[cols]).clip(-6,6);test_x=scale.transform(test[cols]).clip(-6,6)
            clf=LogisticRegression(C=.18,max_iter=160).fit(fit_x,fit.truth.eq(fit.right),sample_weight=weights)
            ps[i][test.index]=clf.predict_proba(test_x)[:,1]
    rows['pbase'],rows['pfull']=ps
    base=ref['predictions'];official=np.array(sub.predictions.str.split().tolist())
    reports={}
    for mode in ('novel','named','joint'):
        val=base.copy();testout=official.copy()
        eligible=(rows.pfull>np.where(rows['rank']==0,.64,.60))&(rows.pfull-rows.pbase>.075)
        if mode!='joint':eligible&=rows.duel.eq(mode)
        choices=rows[eligible].copy()
        choices['gain']=(2*choices.pfull-1)/((choices['rank']+1)*(choices['rank']+2))
        for row in choices.sort_values('gain',ascending=False,kind='stable').drop_duplicates('key').itertuples():
            target=testout if row.seed=='test' else val
            target[row.pos,[row.rank,row.rank+1]]=target[row.pos,[row.rank+1,row.rank]]
        report=paired(ref,val);report['official_changes']=int((official!=testout).any(1).sum())
        report['official_top1']=int((official[:,0]!=testout[:,0]).sum())
        np.savez_compressed(ROOT/f'v8_capture_{mode}_oof.npz',qi=ref['qi'],predictions=val)
        if report['official_changes']:
            sub.predictions=[' '.join(a) for a in testout]
            file=ROOT/f'v8_capture_{mode}_test.csv';sub.to_csv(file,index=False);check_official(file)
        reports[mode]=report;print(mode,report['pooled_test_weighted'],report['official_changes'],flush=True)
    rows.to_pickle(ROOT/'v8_capture_duels.pkl')
    (ROOT/'v8_capture_results.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    run()
