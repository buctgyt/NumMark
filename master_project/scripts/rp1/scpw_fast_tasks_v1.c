/* Exact SHA-256/binary-position fitness accelerator. No random sampling here. */
#include <openssl/sha.h>
#include <omp.h>
#include <stdint.h>
#include <string.h>
static void hash(const SHA256_CTX *prefix,const unsigned char *s,int len,unsigned char *out){
 SHA256_CTX c=*prefix;SHA256_Update(&c,s,len);SHA256_Final(out,&c);
}
static int mod(const unsigned char *b,int m){unsigned int r=0;for(int j=0;j<32;j++)r=(r*256+b[j])%m;return r;}
double scpw_fitness(int n,const unsigned char *repr,const int *lens,int stride,
 const unsigned char *tokens,const int *tlens,int tw,const unsigned char *key,
 const unsigned char *message,int ml,int k,int divisor){
 int ng=(ml+k-1)/k;int count[ng],good[ng];memset(count,0,sizeof(count));memset(good,0,sizeof(good));
 SHA256_CTX prefix;SHA256_Init(&prefix);SHA256_Update(&prefix,key,32);
 #pragma omp parallel for schedule(static) reduction(+:count[:ng],good[:ng])
 for(int i=0;i<n;i++){
  unsigned char first[32],h[32];hash(&prefix,tokens+(i*k)*tw,tlens[i*k],first);hash(&prefix,first,32,h);
  if(mod(h,divisor))continue;int g=mod(h,ng);count[g]++;int len=ml-g*k;if(len>k)len=k;int ok=1;
  for(int j=0;j<len;j++){
   if(j==0)memcpy(h,first,32);else hash(&prefix,tokens+(i*k+j)*tw,tlens[i*k+j],h);
   if(repr[i*stride+mod(h,lens[i])]-'0'!=message[g*k+j]){ok=0;break;}
  }
  good[g]+=ok;
 }
 double result=0;for(int g=0;g<ng;g++)if(count[g])result+=(double)good[g]/count[g];return result/ng;
}
/* IEEE binary64 -> exact finite positional binary string with radix removed.
   Matches scpw_paper_v1.binary_string(...,'digits_only'), including leading 0. */
static int bit(double value,int pos,int *length){
 uint64_t raw;memcpy(&raw,&value,8);int eb=(raw>>52)&2047;uint64_t sig=raw&0xfffffffffffffULL;
 if(raw>>63||eb==2047){*length=-1;return -1;}if(!eb&&!sig){*length=1;return 0;}
 int e=eb?eb-1023:-1022;if(eb)sig|=1ULL<<52;
 int top=63-__builtin_clzll(sig);int tz=__builtin_ctzll(sig);
 int fraction=52-e-tz;if(fraction<0)fraction=0;
 int integer=e>=0?e+1:1;*length=integer+fraction;
 int power=pos<integer?integer-1-pos:-(pos-integer+1);
 int shift=power-e+52;return shift>=0&&shift<=top?(sig>>shift)&1:0;
}
void scpw_matches(const double *values,int n,const unsigned char *hashes,const unsigned char *target,int k,unsigned char *out){
 for(int i=0;i<n;i++){int l;bit(values[i],0,&l);out[i]=l>0;for(int j=0;j<k&&out[i];j++){int pos=mod(hashes+32*j,l);int b=bit(values[i],pos,&l);if(b!=target[j])out[i]=0;}}
}
