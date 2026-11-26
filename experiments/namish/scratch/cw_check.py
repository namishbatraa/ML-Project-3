import warnings; warnings.filterwarnings('ignore')
import sys, pickle, numpy as np, pandas as pd
sys.path.append('/home/claude/work')
exec(open('cw_attach.py').read().split("if __name__ == '__main__':")[0])
L,_,D2=pickle.load(open(f'{D}/pa_s15_s2.pkl','rb')); L=L[L.split.str.startswith('anc')]
qv=pickle.load(open(f'{D}/v13val.pkl','rb')); W=pickle.load(open(f'{D}/shiftw_A.pkl','rb'))
h=qv[qv.sp=='hyena'].copy(); h['key']=[(f'anc|hyena|{s}',x) for s,x in zip(h.split,h.qid)]
w=dict(zip(h.key,W.reindex(h.index).values)); tr_=dict(zip(h.key,h.truth)); base={k:list(b) for k,b in zip(h.key,h.before)}
def knowns_only(b,ps,a=0.5):
    rr={x:1/(j+1) for j,x in enumerate(b)}; z=sum(rr.values()); rr={x:v/z for x,v in rr.items()}
    kn=[x for x,_ in sorted(((x,a*rr.get(x,0)+(1-a)*ps.get(x,0)) for x in (set(rr)|set(ps)) if x!=NEW),key=lambda t:-t[1])]
    pos=b.index(NEW) if NEW in b else None
    return (kn[:5] if pos is None else (kn[:pos]+[NEW]+kn[pos:]))[:5]
def cw(bases,tau_cw=0.7,k_nn=10,tau_att=0.95,tau_mg=0.2):
    out={}
    for s in sorted(set(k[0] for k in bases)):
        ks=[k for k in bases if k[0]==s]; E=L[(L.split==s)&(L.p2>=tau_cw)].sort_values('p2',ascending=False).groupby('a').head(k_nn)
        lab=chinese_whispers([k[1] for k in ks],list(zip(E.a,E.b,E.p2))); cl={}
        for k in ks: cl.setdefault(lab[k[1]],[]).append(k)
        for mem in cl.values():
            votes={}
            for k in mem:
                d=D2[k]; kn=sorted(((x,p) for x,p in d.items() if x!=NEW),key=lambda t:-t[1]); z=sum(p for _,p in kn) or 1
                if kn and kn[0][1]>=tau_att and (kn[0][1]/z-(kn[1][1]/z if len(kn)>1 else 0))>=tau_mg and d.get(NEW,0)<0.5: votes[kn[0][0]]=votes.get(kn[0][0],0)+kn[0][1]
            for k in mem:
                b=bases[k]; out[k]=([max(votes,key=votes.get)]+[x for x in b if x!=max(votes,key=votes.get)])[:5] if votes else b
    return out
v26={k:knowns_only(base[k],D2[k]) for k in h.key}
variants={'v13 (base)':base,'v26 (knowns re-ordered)':v26,'v13 + cluster vote':cw(base),'v26 + cluster vote':cw(v26)}
a0=np.array([ap(base[k],tr_[k]) for k in h.key]); ww=np.array([w[k] for k in h.key]); sp_=h.split.values
for n,o in variants.items():
    a=np.array([ap(o[k],tr_[k]) for k in h.key]); per={s:np.average(a[sp_==s]-a0[sp_==s],weights=ww[sp_==s]) for s in sorted(set(sp_))}
    hold=np.isin(sp_,HOLD['hyena'])
    print(f'{n:26s} all {np.average(a-a0,weights=ww):+.4f} | hold {np.average((a-a0)[hold],weights=ww[hold]):+.4f} | splits better {sum(v>0 for v in per.values())}/5 {[round(v,4) for v in per.values()]} | new-first {np.average([o[k][0]==NEW for k in h.key],weights=ww):.3f}')
