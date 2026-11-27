"""Train a fully connected network to predict two error-correcting codes per gallery animal."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.utils.extmath import randomized_svd

from sift_query_links import catalog_split
from v5_model_evaluation import reference_archives
from wildlife import ROOT, load, normalize


def model_space(x, gallery, query):
    g = normalize(x[gallery])
    center = g.mean(0)
    g = g - center
    q = normalize(x[query]) - center
    _, sigma, vt = randomized_svd(g, n_components=min(256,len(g)-1), n_iter=3,random_state=84265)
    basis = vt.T / np.maximum(sigma, .4*np.median(sigma))**.55
    return normalize(g @ basis), normalize(q @ basis)


def build_codes(g, labels, rng):
    counts = np.bincount(labels)
    means = np.zeros((len(counts),g.shape[1]),dtype='float32')
    np.add.at(means,labels,g)
    means = normalize(means / counts[:,None])
    width = 96
    pairs = rng.integers(len(means),size=(width,2))
    same = pairs[:,0]==pairs[:,1]
    pairs[same,1] = (pairs[same,1]+1)%len(means)
    attributes = means @ (means[pairs[:,0]]-means[pairs[:,1]]).T
    random_code = rng.normal(size=(len(means),width))
    return np.column_stack([a>np.median(a,axis=0) for a in [attributes,random_code]]).astype(int)


def outputs(x, gidx, qidx, labels, views, matched_control=False):
    names,c = np.unique(labels,return_inverse=True)
    g,q = model_space(x,gidx,qidx)
    rng = np.random.default_rng(27391)
    code = build_codes(g,c,rng)
    images = [np.flatnonzero(c==i) for i in range(len(names))]
    # Pair same-animal photographs across viewpoints when available. Singleton
    # classes still have their own distinct bit targets.
    n_extra = min(len(g),8*len(names))
    sampled_classes = rng.choice(len(names),size=n_extra)
    left=[]; right=[]
    for animal in sampled_classes:
        group=images[animal]
        i=rng.choice(group)
        other=group[views[group]!=views[i]]
        j=rng.choice(other if len(other) else group)
        left.append(i); right.append(j)
    coef = rng.uniform(.25,.75,size=(n_extra,1)).astype('float32')
    augmented = normalize(coef*g[left]+(1-coef)*g[right])
    scale = np.sqrt(g.shape[1]).astype('float32')
    train=np.concatenate([g,augmented])*scale
    y=code[np.r_[c,sampled_classes]]
    net=MLPClassifier(hidden_layer_sizes=(224,128),activation='relu',solver='adam',batch_size=128,
                      alpha=.08,learning_rate_init=.0015,max_iter=48,random_state=9650,
                      n_iter_no_change=12,tol=.0003)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        net.fit(train,y)
    h1=np.maximum(0,(q*scale)@net.coefs_[0]+net.intercepts_[0])
    h2=np.maximum(0,h1@net.coefs_[1]+net.intercepts_[1])
    bits=np.clip(h2@net.coefs_[2]+net.intercepts_[2],-10,10)
    h1g=np.maximum(0,(g*scale)@net.coefs_[0]+net.intercepts_[0])
    gh=normalize(np.maximum(0,h1g@net.coefs_[1]+net.intercepts_[1]))
    cos=normalize(h2) @ gh.T
    near=np.stack([cos[:,grp].max(1) for grp in images],axis=1)
    features=[]
    for z,targets in zip(np.hsplit(bits,2),np.hsplit(code,2)):
        signed=(2*targets-1).astype('float32')
        features.extend([z@signed.T/z.shape[1], np.tanh(z*.5)@signed.T/z.shape[1]])
    scores=.5*features[1]+.5*features[3]
    features.extend([near,scores, (np.argsort(np.argsort(-scores,axis=1,kind='stable'),axis=1,kind='stable')+1)])
    result=names,np.stack(features,axis=-1).astype('float32')
    if matched_control:
        control=MLPClassifier(**net.get_params())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            control.fit(train,np.r_[c,sampled_classes])
        return (*result, control.predict_proba(q*scale))
    return result


def generate():
    train,test,frame,x=load(); r=reference_archives()['tail']; vp=frame.viewpoint.fillna('missing').to_numpy()
    seeds=pd.DataFrame({'sp':r['sp'],'split':r['split']}).groupby(['sp','split']).indices
    episodes=[(s,int(k),r['qidx'][ix],r['qi'][ix]) for (s,k),ix in seeds.items() if not (s=='hyena' and k==90131)]
    for s,ix in test.groupby('species').indices.items():
        episodes.append((s,'test',len(train)+ix,test.id.to_numpy()[ix]))
    folder=ROOT/'v8_codebook_cache'
    folder.mkdir(exist_ok=True)
    for s,k,qrows,keys in episodes:
        destination=folder/f'{s}_{k}.npz'
        g,q=catalog_split(train,frame,s,k)
        if not np.array_equal(np.sort(q),np.sort(qrows)) or np.intersect1d(g,qrows).size:
            raise ValueError('Unaligned or overlapping gallery.')
        names,features=outputs(x,g,qrows,train.identity.to_numpy()[g],vp[g])
        np.savez_compressed(destination,qi=keys.astype(str),names=names.astype(str),features=features)
        print(s,k,len(qrows),flush=True)


if __name__=='__main__':
    generate()
