"""Assess residual amplitude as a reranker on a newly drawn labeled catalog."""
import json
import numpy as np
from fresh_retrieval_challenge import fresh_catalog
from gallery_metric_modes import gallery_space
from identity_likelihood import viewpoint_groups
from v8_amplitude import signatures,evidence
from wildlife import ROOT,load,normalize


def scores(order,truth):
    return (order==truth[:,None])@(1/np.arange(1,order.shape[1]+1))


def main():
    train,_,frame,x=load()
    sig=signatures(x)
    raw=normalize(x)
    report={}
    for species in ['leopard','hyena']:
        g,q=fresh_catalog(train,species,20261130)
        names,labels=np.unique(frame.identity.to_numpy()[g],return_inverse=True)
        gm,qm=gallery_space(x,g,q,labels)
        center=raw[g].mean(0)
        cosine=.65*(qm@gm.T)+.35*(normalize(raw[q]-center)@normalize(raw[g]-center).T)
        sims=np.stack([cosine[:,labels==i].max(1) for i in range(len(names))],axis=1)
        rank=np.argsort(-sims,axis=1,kind='stable')[:,:5]
        base=names[rank].astype(str)
        logits=12*np.take_along_axis(sims,rank,axis=1)
        truth=frame.identity.to_numpy()[q]
        mask=np.isin(truth,names)
        rs={'baseline':scores(base[mask],truth[mask])}
        shuffled=sig.copy(); rng=np.random.default_rng(500139)
        view=viewpoint_groups(frame.viewpoint.fillna('missing').to_numpy())
        for side in np.unique(view[g]):
            key=g[view[g]==side]
            shuffled[key]=sig[rng.permutation(key)]
        for title,probe in [('within_view_shuffled',shuffled),('amplitude',sig)]:
            geom,amp,_=evidence(probe,x,frame,g,q,base)
            llr=.5*(amp[:,:,0]+np.where(geom[:,:,1]>0,amp[:,:,2],amp[:,:,0]))
            ordered=np.argsort(-(logits+2*llr),axis=1,kind='stable')
            after=np.take_along_axis(base,ordered,axis=1)
            rs[title]=scores(after[mask],truth[mask])
        out={k:float(d.mean()) for k,d in rs.items()}
        animals, xid, counts=np.unique(truth[mask],return_inverse=True,return_counts=True)
        boot=rng.multinomial(len(animals),np.full(len(animals),1/len(animals)),4000)
        for control in ['baseline','within_view_shuffled']:
            delta=rs['amplitude']-rs[control]
            div=boot@np.bincount(xid,weights=delta)/(boot@counts)
            out['vs_'+control]={'delta':float(delta.mean()),'ci95':np.quantile(div,[.025,.975]).tolist()}
        out['known']=int(mask.sum()); report[species]=out
        print(species,out,flush=True)
    (ROOT/'v8_amplitude_fresh_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
