/* Exact HMAC-SHA256 with fixed 32-byte key; scalar index uint32 big endian.
   Precomputed SHA states avoid Python overhead; outputs match Python hmac. */
#include <openssl/sha.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
void owb_hash(const unsigned char *key,const char *domain,size_t dlen,size_t n,unsigned char *out){
  unsigned char ip[64],op[64],msg[4],inner[32]; SHA256_CTX a,b,x,y;
  for(int i=0;i<64;i++){ip[i]=(i<32?key[i]:0)^0x36;op[i]=(i<32?key[i]:0)^0x5c;}
  SHA256_Init(&a);SHA256_Update(&a,ip,64);SHA256_Update(&a,domain,dlen);
  SHA256_Init(&b);SHA256_Update(&b,op,64);
  for(size_t j=0;j<n;j++){
    uint32_t p=(uint32_t)j;msg[0]=p>>24;msg[1]=p>>16;msg[2]=p>>8;msg[3]=p;
    x=a;SHA256_Update(&x,msg,4);SHA256_Final(inner,&x);
    y=b;SHA256_Update(&y,inner,32);SHA256_Final(out+32*j,&y);
  }
}
