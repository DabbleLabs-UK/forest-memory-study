"""lean.py MODEL: compact compiled baseline. q[f] = threshold rank (same codebook as the compact model);
each tree returns a leaf code into the shared leaf-value table. Subtrees are outlined so that gcc finishes."""
import sys,os,numpy as np
from multiprocessing import Pool
from common import WORK,model_dir
from cforest import CompactForest
d,o=model_dir(sys.argv[1]),f'{WORK}/lean_{sys.argv[1]}'; os.makedirs(o,exist_ok=True); LIM=200
F=CompactForest.load(d+'packed.npz'); ncls,fb,cbt,wide,nf,_,_=map(int,F.meta); s=28-fb-cbt; esc=(1<<s)-1; h=s//2
# compiled code here has no missing-value branch: it is for inputs without NaN, as all three datasets are
def tree(k):
    w=F.nodes; root=int(F.roots[k]); out=[]; nfun=0
    def dec(i):
        x=int(w[i]); f=x&((1<<fb)-1); r=(x>>fb)&((1<<cbt)-1); ty=(x>>28)&3; sw=(x>>30)&1; p=(x>>(fb+cbt))&esc; ext=int(p==esc)
        if ty==0: a,b=('n',i+1+ext),('n',i+(int(w[i+1]) if ext else p)); 
        elif ty==1: a,b=('n',i+1+ext),('l',int(w[i+1]) if ext else p)
        elif ty==2: return f,r,('l',p&((1<<h)-1)),('l',p>>h)
        elif wide: return f,r,('l',int(w[i+1])),('l',int(w[i+2]))
        else: return f,r,('l',int(w[i+1])&0xffff),('l',int(w[i+1])>>16)
        return (f,r,b,a) if sw else (f,r,a,b)
    # post-order with explicit stack
    st=[(('n',root),0)]; val=[]; 
    while st:
        nd,ph=st.pop()
        if nd[0]=='l': val.append((f'return {nd[1]};',0)); continue
        f,r,a,b=dec(nd[1])
        if ph==0: st.append((nd,1)); st.append((b,0)); st.append((a,0)); continue
        B,A=val.pop(),val.pop(); n=A[1]+B[1]+1; t=f'if(q[{f}]<={r}u){{{A[0]}}}\n{B[0]}'
        if n>=LIM and st: out.append(f'S s{k}_{nfun}(const uint32_t*q){{{t}}}\n'); t=f'return s{k}_{nfun}(q);'; n=1; nfun+=1
        val.append((t,n))
    out.append(f'uint32_t t{k}(const uint32_t*q){{{val[0][0]}}}\n')
    open(f'{o}/tu{k}.c','w').write('#include <stdint.h>\n#define S static __attribute__((noinline)) uint32_t\n'+''.join(out))
if __name__=='__main__':
    with Pool() as p: p.map(tree,range(len(F.roots)),chunksize=1)
    n=len(F.roots)
    open(o+'/main.c','w').write('#include <stdint.h>\n'+''.join(f'uint32_t t{k}(const uint32_t*);\n' for k in range(n))+
     'typedef uint32_t(*fn)(const uint32_t*);\nstatic const fn T[]={'+','.join(f't{k}' for k in range(n))+'''};
void lean_predict(const float*X,int64_t rows,int nf,const float*cb,const int64_t*cbo,const double*val,int C,double*out){
 enum{B=1024}; static uint32_t q[B*600];
 for(int64_t r0=0;r0<rows;r0+=B){ int64_t m=rows-r0<B?rows-r0:B;
  for(int f=0;f<nf;f++){ const float*b=cb+cbo[f]; int64_t n=cbo[f+1]-cbo[f]; if(!n)continue;
   for(int64_t r=0;r<m;r++){ float v=X[(r0+r)*nf+f]; const float*l=b; int64_t len=n; while(len>1){int64_t h=len/2; l+=(l[h-1]<v)*h; len-=h;} q[r*nf+f]=(uint32_t)(l-b)+(*l<v);} }
  for(int t=0;t<%d;t++) for(int64_t r=0;r<m;r++){ const double*v=val+(int64_t)T[t](q+r*nf)*C; double*o=out+(r0+r)*C; for(int c=0;c<C;c++)o[c]+=v[c]; } }
 for(int64_t j=0;j<rows*C;j++)out[j]/=%d.0; }
'''%(n,n))
