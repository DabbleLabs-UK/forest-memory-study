// Independent structural check: walk scikit-learn arrays and the packed words together.
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
// returns 0 ok, else error code; *used = words consumed; visited nodes in *seen
int64_t walk(const int64_t*L,const int64_t*R,const int64_t*F,const double*T,const uint8_t*nl,const double*V,int64_t vs,
 const uint32_t*w,int64_t root,const float*cb,const int64_t*cbo,const double*val,int C,int fb,int cb_,int wide,int64_t*used,int64_t*seen){
 int s=28-fb-cb_; uint32_t esc=(uint32_t)((1ull<<s)-1); int h=s/2; int64_t cap=1<<16,top=0; int64_t*st=malloc(16*cap);
 *used=0;*seen=0;
#define LEAF(u,code) do{ (*seen)++; if(L[u]>=0) return 10; if(memcmp(V+(u)*vs,val+(int64_t)(code)*C,8*C)) return 11; }while(0)
 if(root<0){ LEAF(0,-root-1); free(st); return 0; }
 st[0]=0;st[1]=root;top=1;
 while(top){ top--; int64_t u=st[2*top],i=st[2*top+1]; uint32_t x=w[i]; (*seen)++; (*used)++;
  if(L[u]<0) return 1;
  uint32_t f=x&((1u<<fb)-1), rk=(x>>fb)&((1u<<cb_)-1); 
  if((int64_t)f!=F[u]) return 2;
  if(cbo[f]+rk>=cbo[f+1]) return 3;
  float fl=(float)T[u]; if((double)fl>T[u]) fl=nextafterf(fl,-INFINITY);
  float g=cb[cbo[f]+rk]; if(!(g==fl)) return 4;               // -0 == +0 is fine for <=
  if(rk && !(cb[cbo[f]+rk-1]<g)) return 5;                    // codebook strictly increasing
  if((x>>31)!=(nl[u]!=0)) return 6;
  int ty=(x>>28)&3, sw=(x>>30)&1; uint32_t p=s?(x>>(fb+cb_))&esc:0; int ext=p==esc;
  int64_t a=L[u],b=R[u]; if(top+2>cap){cap*=2;st=realloc(st,16*cap);}
  if(ty==0){ int64_t o=ext?w[i+1]:p; *used+=ext; int64_t c1=sw?b:a,c2=sw?a:b; if(L[c1]<0||L[c2]<0) return 7;
    st[2*top]=c1;st[2*top+1]=i+1+ext;top++; st[2*top]=c2;st[2*top+1]=i+o;top++; }
  else if(ty==1){ int64_t in=sw?b:a,lf=sw?a:b; uint32_t c=ext?w[i+1]:p; *used+=ext; LEAF(lf,c); if(L[in]<0) return 8;
    st[2*top]=in;st[2*top+1]=i+1+ext;top++; }
  else if(ty==2){ LEAF(a,p&((1u<<h)-1)); LEAF(b,p>>h); }
  else if(wide){ LEAF(a,w[i+1]); LEAF(b,w[i+2]); *used+=2; }
  else { LEAF(a,w[i+1]&0xffff); LEAF(b,w[i+1]>>16); *used+=1; }
 } free(st); return 0; }
