// Plain rival: 12 bytes per internal node {float32 threshold, u64: feature 10 | type 2 | leaf-left 1 | nan-left 1 | payload 50}. No ranks, no codebook.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct __attribute__((packed)) { float t; uint64_t b; } N;
int64_t emit12(const int64_t*L,const int64_t*R,const int64_t*F,const float*T,const uint8_t*nl,const int64_t*lc,N*o,int64_t base,int64_t n){
 if(L[0]<0) return 0; int64_t*st=malloc(16*(n+2)),top=1,c=base; st[0]=0;st[1]=-1;
 while(top){ top--; int64_t u=st[2*top],pt=st[2*top+1],i=c++; if(pt>=0) o[pt].b|=(uint64_t)(i-pt)<<14;
  int64_t a=L[u],b=R[u]; int al=L[a]<0,bl=L[b]<0; o[i].t=T[u]; uint64_t w=(uint64_t)F[u]|(uint64_t)(nl[u]!=0)<<13;
  if(al&&bl) w|=2ull<<10|(uint64_t)lc[a]<<14|(uint64_t)lc[b]<<39;
  else if(al||bl){ w|=1ull<<10|(uint64_t)al<<12|(uint64_t)lc[al?a:b]<<14; st[2*top]=al?b:a;st[2*top+1]=-1;top++; }
  else { st[2*top]=b;st[2*top+1]=i;top++; st[2*top]=a;st[2*top+1]=-1;top++; }
  o[i].b=w; } free(st); return c-base; }
void pred12(const N*nd,const int64_t*roots,int64_t nt,const double*val,int C,const float*X,int64_t rows,int nf,double*out){
 enum{B=1024,K=32};
 for(int64_t r0=0;r0<rows;r0+=B){ int64_t r1=r0+B<rows?r0+B:rows;
  for(int64_t t=0;t<nt;t++){ if(roots[t]<0){ for(int64_t r=r0;r<r1;r++) for(int k=0;k<C;k++) out[r*C+k]+=val[(-roots[t]-1)*C+k]; continue; }
   int64_t ix[K],rw[K],nx=r0; int ac=0; while(ac<K&&nx<r1) ix[ac]=roots[t],rw[ac++]=nx++;
   while(ac>0) for(int c=0;c<ac;c++){ int64_t i=ix[c]; uint64_t b=nd[i].b; float v=X[rw[c]*nf+(b&1023)]; int gl=(v<=nd[i].t)|((int)(b>>13&1)&(v!=v)); int ty=b>>10&3; int64_t code;
     if(ty==0){ ix[c]=i+(gl?1:(int64_t)(b>>14)); __builtin_prefetch(nd+ix[c]); continue; }
     if(ty==1){ if(gl!=(int)(b>>12&1)){ ix[c]=i+1; continue; } code=b>>14; }
     else code=gl?(b>>14&0x1ffffff):(b>>39);
     const double*vv=val+code*C; double*o=out+rw[c]*C; for(int k=0;k<C;k++)o[k]+=vv[k];
     if(nx<r1) ix[c]=roots[t],rw[c]=nx++; else { ac--; ix[c]=ix[ac];rw[c]=rw[ac];c--; } } } }
 for(int64_t j=0;j<rows*C;j++)out[j]/=(double)nt; }
