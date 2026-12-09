/* HMAC-SHA256 over domain || uint64 row ID, then optional second keyed hash.
   New local helper; verified against Python hmac in test_three_adapted_v4.py. */
#include <openssl/sha.h>
#include <stdint.h>
#include <stddef.h>
void hash_ids_v4(const unsigned char *key,const unsigned char *domain,size_t dlen,const uint64_t *ids,size_t n,int twice,unsigned char *out){
 unsigned char ip[64],op[64],msg[8],inner[32],digest[32];SHA256_CTX a,b,base,x,y;
 for(int i=0;i<64;i++){ip[i]=(i<32?key[i]:0)^0x36;op[i]=(i<32?key[i]:0)^0x5c;}
 SHA256_Init(&base);SHA256_Update(&base,ip,64);a=base;SHA256_Update(&a,domain,dlen);SHA256_Init(&b);SHA256_Update(&b,op,64);
 for(size_t j=0;j<n;j++){
  for(int i=0;i<8;i++)msg[7-i]=(ids[j]>>(8*i))&255;
  x=a;SHA256_Update(&x,msg,8);SHA256_Final(inner,&x);y=b;SHA256_Update(&y,inner,32);SHA256_Final(digest,&y);
  if(twice){x=base;SHA256_Update(&x,digest,32);SHA256_Final(inner,&x);y=b;SHA256_Update(&y,inner,32);SHA256_Final(digest,&y);}
  for(int i=0;i<32;i++)out[32*j+i]=digest[i];
 }
}
