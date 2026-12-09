"""Li et al. TDSC2005, section2/Figs1-2, explicit numerical adaptation.

Five independent keyed PRF outputs replace unspecified cryptographic sequence
generator S. Public stable IDs, gamma1, xi1, 64-bit recipient fingerprints,
strict-majority recovery. No Boneh-Shaw collusion-resistance claim.
"""
import hashlib,hmac
import numpy as np
from .classic_numeric_v1 import LiFingerprint

NAME='Li2005-adapted'

def buyer_code(key,buyer):
    return hashlib.sha256(key+str(buyer).encode()).digest()[:8]

class Li2005(LiFingerprint):
    name=NAME
    def __init__(self,ids,gamma=1,xi=1):
        super().__init__(ids,'T',gamma,xi)
        self.capability=dict(function='message',original_access=False,secret_key=True,
            identity='Li2005-Fig1-Fig2-S1toS5-numeric-v1',
            adaptation='HMAC-SHA256 counter PRF supplies unspecified cryptographic generator; signed lattice; public persistent row IDs; fixed field order; key+buyer SHA256 64-bit fingerprint',
            ownership_rule='exact64-bit recipient match in addition to calibrated presence detection',
            collusion_resistance='not implemented or claimed; paper section5 is separate')
        self.p.update(generator='HMAC-SHA256 seeded by key and public row ID, five domain-separated counter outputs',buyer_code='SHA256(key||buyer)[:8]')

    def positions(self,x,key):
        if len(x)!=len(self.ids):raise ValueError('Candidate IDs must align with rows')
        for row,rid in enumerate(self.ids):
            root=hmac.new(key,str(rid).encode(),'sha256').digest()
            s=[int.from_bytes(hmac.new(root,i.to_bytes(4,'big'),'sha256').digest(),'big') for i in range(1,6)]
            if s[0]%self.gamma==0:
                yield row,s[1]%x.shape[1],s[2]%self.xi,s[4]%self.information_bits,s[3]%2
