#include <openssl/sha.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
static void be32(unsigned char *p,uint32_t v){for(int k=3;k>=0;k--){p[k]=v&255;v>>=8;}}
static void be64(unsigned char *p,uint64_t v){for(int k=7;k>=0;k--){p[k]=v&255;v>>=8;}}
static uint64_t mod256(const unsigned char *p,uint64_t m){uint64_t r=0;for(int k=0;k<32;k++)r=(r*256+p[k])%m;return r;}
/* PK = three uint32 BE indices, in time/latitude/longitude order.
   EXACT paper nested SHA, not HMAC. Arrays point-major then time. */
void ak_records(const unsigned char *key,const uint32_t *lat,const uint32_t *lon,
 size_t np,size_t nt,uint32_t t0,unsigned char *digest,unsigned char *marks){
 SHA256_CTX base,a,b;unsigned char pk[12],inner[32];
 SHA256_Init(&base);SHA256_Update(&base,key,32);
 for(size_t p=0;p<np;p++)for(size_t t=0;t<nt;t++){
  size_t i=p*nt+t;be32(pk,t0+t);be32(pk+4,lat[p]);be32(pk+8,lon[p]);
  a=base;SHA256_Update(&a,pk,12);SHA256_Final(inner,&a);marks[i]=inner[31]&1;
  b=base;SHA256_Update(&b,inner,32);SHA256_Final(digest+32*i,&b);
 }
}
/* Native selection and marking, no masking/skipping based on the mark value. */
void ak_apply(const int16_t *x,int16_t *y,const unsigned char *dig,const unsigned char *mark,
 size_t n,uint64_t gamma,unsigned xi,uint64_t *stats){
 stats[0]=stats[1]=stats[2]=0;
 for(size_t i=0;i<n;i++){
  y[i]=x[i];if(mod256(dig+32*i,gamma))continue;
  unsigned j=mod256(dig+32*i,xi);uint16_t bit=(uint16_t)1<<j;
  stats[0]++;stats[1]+=(((uint16_t)x[i]>>j)&1)==mark[i];
  y[i]=(int16_t)(((uint16_t)x[i]&~bit)|(mark[i]?bit:0));stats[2]+=y[i]!=x[i];
 }
}
void ak_detect(const int16_t *x,const unsigned char *key,const uint32_t *lat,const uint32_t *lon,
 size_t np,size_t nt,uint32_t t0,uint64_t gamma,unsigned xi,uint64_t *stats){
 SHA256_CTX base,a,b;unsigned char pk[12],inner[32],dig[32];stats[0]=stats[1]=0;
 SHA256_Init(&base);SHA256_Update(&base,key,32);
 for(size_t p=0;p<np;p++)for(size_t t=0;t<nt;t++){
  be32(pk,t0+t);be32(pk+4,lat[p]);be32(pk+8,lon[p]);
  a=base;SHA256_Update(&a,pk,12);SHA256_Final(inner,&a);
  b=base;SHA256_Update(&b,inner,32);SHA256_Final(dig,&b);
  if(mod256(dig,gamma))continue;
  unsigned j=mod256(dig,xi);stats[0]++;stats[1]+=(((uint16_t)x[p*nt+t]>>j)&1)==(inner[31]&1);
 }
}
/* Reference HMAC-SHA256, uint64 BE coefficient ordinal. */
void dw_records(const unsigned char *key,const char *domain,size_t len,size_t n,unsigned char *out){
 unsigned char ip[64],op[64],msg[8],inner[32];SHA256_CTX a,b,x,y;
 for(int i=0;i<64;i++){ip[i]=(i<32?key[i]:0)^0x36;op[i]=(i<32?key[i]:0)^0x5c;}
 SHA256_Init(&a);SHA256_Update(&a,ip,64);SHA256_Update(&a,domain,len);
 SHA256_Init(&b);SHA256_Update(&b,op,64);
 for(size_t i=0;i<n;i++){be64(msg,i);x=a;SHA256_Update(&x,msg,8);SHA256_Final(inner,&x);y=b;SHA256_Update(&y,inner,32);SHA256_Final(out+32*i,&y);}
}
