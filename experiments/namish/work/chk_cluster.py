import warnings; warnings.filterwarnings('ignore')
from exp_w import *
V,q,_,_=tables('C',L20,True); VA,qA,_,_=tables('A',L6,False)
pa,pca=pickle.load(open('/home/claude/data/dec4_pred_A_std.pkl','rb')); r=decide(qA,VA,dict(zip(qA.index,pa)),pca,0.05)
q['p1']=[r[i][0] for i in q.index]; q['w']=W
kc=q[(q.truth!=NEW)&(q.p1==NEW)]
L=L20[L20.inl>=8]; nb={}
for s,a,b,i in zip(L.split,L.a,L.b,L.inl): nb.setdefault((s,a),{})[b]=max(i,nb.get((s,a),{}).get(b,0)); nb.setdefault((s,b),{})[a]=max(i,nb.get((s,b),{}).get(a,0))
idx={(s,qq):i for i,s,qq in zip(q.index,q.split,q.qid)}
ident=dict(zip(tr.id,tr.identity))
rows=[]
for i,rw in kc.iterrows():
    n1=nb.get((rw.split,rw.qid),{})
    same=[b for b in n1 if ident[b]==rw.truth]; wrong=[b for b in n1 if ident[b]!=rw.truth]
    solved=[b for b in same if (rw.split,b) in idx and q.at[idx[(rw.split,b)],'p1']==rw.truth]
    rows.append(dict(w=rw.w,sp=rw.sp,has_link=len(n1)>0,link_same=len(same)>0,link_wrong=len(wrong)>0,link_solved=len(solved)>0))
R=pd.DataFrame(rows)
for sp,d in R.groupby('sp'):
    f=lambda c:np.average(d[c],weights=d.w)
    print(f'{sp}: known-called-new n={len(d)} | has a verified test link {f("has_link"):.2f} | link to same animal {f("link_same"):.2f} | link to a SOLVED photo of same animal {f("link_solved"):.2f} | link to other animal {f("link_wrong"):.2f}')
# and the same-animal linked photos: what are true-animal photos in test per animal on average?
