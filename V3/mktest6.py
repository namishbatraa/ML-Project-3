from config import *
import warnings; warnings.filterwarnings('ignore')
from feats6 import *
import pickle
if __name__=='__main__':
    pool=Pool(2); out=[]
    for sp in ['hyena','leopard']:
        gs=np.where(tr.species.values==sp)[0]; qs=np.where(te.species.values==sp)[0]
        df=build(te.id.values[qs],tr.id.values[gs],tr.identity.values[gs],Xte[qs],Xtr[gs],pool); df['sp']=sp; df['qi']=df.qid; out.append(df); print(sp,flush=True)
    pickle.dump(pd.concat(out,ignore_index=True),open(WORK+'testfeats6.pkl','wb'))
