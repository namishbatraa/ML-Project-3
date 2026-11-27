"""Matched softmax and binary-code MLPs on a new catalog sampled from supplied training data."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

from fresh_retrieval_challenge import fresh_catalog
from v8_codebook import outputs
from wildlife import ROOT,load

SEED=27182843


def run():
    train,_,frame,x=load()
    obs=frame.viewpoint.fillna('missing').to_numpy()
    report={}
    for species in ('hyena','leopard'):
        gallery,query=fresh_catalog(train,species,SEED)
        names,features,direct=outputs(x,gallery,query,train.identity.to_numpy()[gallery],obs[gallery],matched_control=True)
        y=np.searchsorted(names,train.identity.to_numpy()[query])
        known=np.isin(train.identity.to_numpy()[query],names)
        learned=features[:,:,5]
        order=np.argsort(-direct,axis=1,kind='stable')[:,:5]
        alt=np.argsort(-learned,axis=1,kind='stable')[:,:5]
        budget=order.copy()
        for j in range(len(query)):
            budget[j,-1]=next(k for k in alt[j] if k not in budget[j,:4])
        rows={}
        for method,listing in [('direct',order),('code',alt),('direct4_code1',budget)]:
            hits=listing[known]==y[known,None]
            rows[method]=dict(map=float((hits @ (1/np.arange(1.,6))).mean()),
                              top1=float(hits[:,0].mean()), recall5=float(hits.any(1).mean()))
        gain=~(order[known]==y[known,None]).any(1)&(budget[known]==y[known,None]).any(1)
        loss=(order[known]==y[known,None]).any(1)&~(budget[known]==y[known,None]).any(1)
        names_q=train.identity.to_numpy()[query][known]
        animals,cl=np.unique(names_q,return_inverse=True)
        cnt=np.bincount(cl); diff=np.bincount(cl,weights=gain.astype(float)-loss.astype(float))
        rng=np.random.default_rng(98150)
        bootstrap=rng.multinomial(len(animals),np.full(len(animals),1/len(animals)),4000)
        rows['budget_recall_delta']=dict(wins=int(gain.sum()),losses=int(loss.sum()),
                    ci95=np.quantile((bootstrap@diff)/(bootstrap@cnt),[.025,.975]).tolist())
        rows['detect_known_auc']=dict(direct=float(roc_auc_score(known,direct.max(1))),
                                     code=float(roc_auc_score(known,learned.max(1))))
        report[species]=dict(n_query=len(query),n_known=int(known.sum()),methods=rows)
        print(species,report[species],flush=True)
    (ROOT/'v8_codebook_fresh_results.json').write_text(json.dumps(dict(seed=SEED,species=report),indent=2)+'\n')


if __name__=='__main__':
    run()
