from config import *
import numpy as np, pandas as pd, os, pickle
D=DATA
out={}
for split,pre in [('train','tr'),('test','te')]:
    d=f'{D}/sift_features_{split}.npz'
    ids=pd.read_csv(f'{D}/{split}.csv').id
    for i in ids:
        out[i]=(np.load(f'{d}/{i}_xy.npy'), np.load(f'{d}/{i}_desc.npy'))
pickle.dump(out,open(WORK+'sift.pkl','wb'),protocol=4)
print(len(out))
