"""split.py IN.c OUT.c [LIM]: outline subtrees of a TL2cgen unit into separate functions. Every test and leaf statement
is copied unchanged; only a call is inserted where a subtree was."""
import sys
src,dst=sys.argv[1:3]; LIM=int(sys.argv[3]) if len(sys.argv)>3 else 200
k=src.rsplit('tu',1)[1][:-2]; out=open(dst,'w')
out.write('#include "header.h"\n#define SUB static __attribute__((noinline)) void\n')
stack=[]; cur=[[],0]; nf=0; body=False
with open(src) as f:
    for ln in f:
        s=ln.strip()
        if s.startswith('void predict_unit'): body=True; head=s; stack=[]; cur=[[],0]; continue
        if not body or not s or s.startswith('unsigned int tmp'): continue
        if s.startswith('if ('): stack.append(cur); cur=[[s],1]
        elif s=='} else {': cur[0].append(s)
        elif s=='}':
            if not stack:
                out.write(head+'\n'+'\n'.join(cur[0])+'\n}\n'); body=False; continue
            cur[0].append(s); par=stack.pop(); t,n=cur
            if n>=LIM and stack:
                out.write(f'SUB s{k}_{nf}(union Entry* data, double* result) {{\n'+'\n'.join(t)+'\n}\n'); t=[f's{k}_{nf}(data, result);']; n=1; nf+=1
            par[0].extend(t); par[1]+=n; cur=par
        else: cur[0].append(s)
assert not body and not stack
