/* Exact HGW SHA256(key || SHA256(key || uint64_be(pk))) modulo ng.
   Prefix contexts are copied; no algorithm or primary-key change. */
#include <openssl/sha.h>
#include <stdint.h>
#include <stddef.h>
void hgw_groups_v5(const unsigned char *key, const uint64_t *pk, size_t n,
                   uint32_t ng, uint32_t *out) {
    SHA256_CTX base, a; unsigned char msg[8], inner[32], digest[32];
    SHA256_Init(&base); SHA256_Update(&base, key, 32);
    for (size_t j=0;j<n;j++) {
        for(int i=0;i<8;i++) msg[7-i]=(pk[j]>>(8*i))&255;
        a=base; SHA256_Update(&a,msg,8); SHA256_Final(inner,&a);
        a=base; SHA256_Update(&a,inner,32); SHA256_Final(digest,&a);
        uint64_t r=0; for(int i=0;i<32;i++) r=(r*256+digest[i])%ng;
        out[j]=(uint32_t)r;
    }
}
