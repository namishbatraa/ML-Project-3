from ev import *
from sklearn.decomposition import PCA
def raw(gs,qs): return l2n(Xtr[qs])@l2n(Xtr[gs]).T
mu_all=X.mean(0)
def centered(gs,qs): return l2n(Xtr[qs]-mu_all)@l2n(Xtr[gs]-mu_all).T
def pcaw(dim):
    p=PCA(dim,whiten=True).fit(l2n(X))   # unsupervised fit on train+test features
    def f(gs,qs): return l2n(p.transform(l2n(Xtr[qs])))@l2n(p.transform(l2n(Xtr[gs]))).T
    return f
print('raw'); evaluate(raw)
print('centered'); evaluate(centered)
for d in [128,256,512]:
    print('pcaw',d); evaluate(pcaw(d))
