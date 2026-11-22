"""Feature-only wildlife re-identification experiments and submission generation."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('WILDLIFE_DATA_DIR','/Users/shashank_mona/Downloads/projectwild3'))

def load():
    # Metadata/global-feature stages can use the original ZIP without extracting
    # the JPEGs. SIFT preparation stages still require the extracted directories.
    if DATA.is_file() and DATA.suffix.lower() == '.zip':
        with ZipFile(DATA) as archive:
            prefix = 'reid_student_data_main/'
            train = pd.read_csv(BytesIO(archive.read(prefix + 'train.csv')))
            test = pd.read_csv(BytesIO(archive.read(prefix + 'test.csv')))
            ids = pd.read_csv(BytesIO(archive.read(prefix + 'miewid_ids.csv'))).id
            features = np.load(BytesIO(archive.read(prefix + 'miewid_features.npy')), allow_pickle=False)
    else:
        d = DATA / 'reid_student_data_main'
        train, test = pd.read_csv(d/'train.csv'), pd.read_csv(d/'test.csv')
        ids = pd.read_csv(d/'miewid_ids.csv').id
        features = np.load(d/'miewid_features.npy', allow_pickle=False)
    if not ids.is_unique or features.shape != (len(ids), 2152):
        raise ValueError('Global descriptors must have unique IDs and shape (images, 2152)')
    if not train.id.is_unique or not test.id.is_unique or set(train.id) & set(test.id):
        raise ValueError('Train/test IDs must be unique and disjoint')
    lookup = dict(zip(ids, range(len(ids))))
    frame = pd.concat([train, test], ignore_index=True)
    x = features[[lookup[i] for i in frame.id]].astype(np.float32)
    return train, test, frame, x

def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def split(train, seed):
    rng = np.random.default_rng(seed)
    gallery, queries = [], []
    for species, part in train.groupby('species'):
        identities = part.identity.unique().copy()
        rng.shuffle(identities)
        unknown = set(identities[:round(len(identities)*.15)])
        for identity, group in part.groupby('identity'):
            ix = group.index.to_numpy().copy(); rng.shuffle(ix)
            if identity in unknown:
                queries.extend(ix)
            else:
                n = max(1, round(len(ix)*.25)) if len(ix)>1 else 0
                queries.extend(ix[:n]); gallery.extend(ix[n:])
    return np.array(gallery), np.array(queries)

def identity_scores(sim, gallery, frame):
    labels = frame.iloc[gallery].identity.to_numpy()
    identities = np.unique(labels)
    scores = np.stack([np.max(sim[:, labels==i], axis=1) for i in identities], axis=1)
    return identities, scores

def evaluate(scores, identities, truth, thresholds):
    order = np.argsort(-scores, axis=1)[:,:5]
    ranked = identities[order]
    top = np.take_along_axis(scores,order,axis=1)[:,0]
    known = np.isin(truth, identities)
    results=[]
    for t in thresholds:
        vals = np.take_along_axis(scores,order,axis=1)
        pos = np.minimum((vals>t).sum(axis=1),4)
        pred = ranked.copy()
        for k in range(5):
            mask=pos==k
            pred[mask,k]='new_individual'
            pred[mask,k+1:]=ranked[mask,k:4]
        target = np.where(known,truth,'new_individual')
        ap = ((pred==target[:,None])/np.arange(1,6)).sum(axis=1)
        results.append((float(ap.mean()),float(t),float(ap[known].mean()),float(ap[~known].mean())))
    return max(results), (known.mean(), np.mean(ranked[known,0]==truth[known]))

def baseline():
    train,test,frame,x = load(); x=normalize(x)
    sim=x@x.T
    sim[frame.species.to_numpy()[:,None]!=frame.species.to_numpy()[None,:]]=-10
    np.save(ROOT/'cosine.npy',sim)
    for seed in [42,2026,123]:
        g,q=split(train,seed)
        for species in ['hyena','leopard']:
            qq=q[frame.iloc[q].species.to_numpy()==species]
            gg=g[frame.iloc[g].species.to_numpy()==species]
            identities,scores=identity_scores(sim[np.ix_(qq,gg)],gg,frame)
            print(seed,species,len(qq),evaluate(scores,identities,frame.iloc[qq].identity.to_numpy(),np.arange(.3,.951,.01)),flush=True)

if __name__=='__main__':
    baseline()
