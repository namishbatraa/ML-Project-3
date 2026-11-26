from ev import *
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
P={}
def pcaw_feat(d):
    if d not in P: P[d]=l2n(PCA(d,whiten=True,random_state=0).fit(l2n(X)).transform(l2n(X)))
    Z=P[d]; return Z[[pos[i] for i in tr.id]]
def pcaw(d):
    Z=pcaw_feat(d)
    return lambda gs,qs: Z[qs]@Z[gs].T
def lda(d,ncomp=None,shrink=0.5,mix=0.0):
    Z=pcaw_feat(d)
    def f(gs,qs):
        l=LDA(solver='eigen',shrinkage=shrink,n_components=ncomp).fit(Z[gs],tr.identity.values[gs])
        A=l2n(l.transform(Z[gs])); B=l2n(l.transform(Z[qs]))
        s=B@A.T
        if mix: s=(1-mix)*s+mix*(Z[qs]@Z[gs].T)
        return s
    return f
for d in [768,1024]:
    print('pcaw',d); evaluate(pcaw(d),verbose=False)
for sh in [0.3,0.7]:
    print('lda 512 shrink',sh); evaluate(lda(512,None,sh),verbose=False)
print('lda 512 0.5 mix .5'); evaluate(lda(512,None,0.5,0.5),verbose=False)
