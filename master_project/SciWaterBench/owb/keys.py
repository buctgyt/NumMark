import ctypes, hashlib, hmac
from pathlib import Path
import numpy as np
_LIB=ctypes.CDLL(str(Path(__file__).with_name('fast_hash.so')))
_LIB.owb_hash.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p]

def hash_records(key,domain,n):
    if len(key)!=32 or n>=2**32: raise ValueError('key/index size')
    result=np.empty((n,32),dtype=np.uint8)
    _LIB.owb_hash(key,domain,len(domain),n,result.ctypes.data)
    return result

def hash_order(records):
    # Exact full-digest lexicographic ordering. Radix-sort the first uint64;
    # sort any equal-prefix group by ALL remaining bytes (never truncate HMAC).
    first=records[:,:8].copy().view('>u8').ravel().astype(np.uint64)
    order=np.argsort(first,kind='stable')
    sorted_first=first[order]
    ties=np.flatnonzero(sorted_first[1:]==sorted_first[:-1])
    if ties.size:
        groups=np.split(ties,np.flatnonzero(np.diff(ties)>1)+1)
        for group in groups:
            begin,end=int(group[0]),int(group[-1])+2
            ids=order[begin:end].copy()
            local=records[ids].copy().view(np.dtype([(f'w{i}','>u8') for i in range(4)])).reshape(-1)
            order[begin:end]=ids[np.argsort(local,order=['w0','w1','w2','w3'],kind='stable')]
    return order

def uniforms(records):
    j=records[:,:8].copy().view('>u8').ravel().astype(np.uint64)
    return (j>>np.uint64(11)).astype(np.float64)/2**53

def derived_key(master,label):
    if len(master)!=32: raise ValueError('256-bit master required')
    return hmac.new(master,label.encode(),hashlib.sha256).digest()


def hkdf_sha256(master: bytes, label: str, length: int = 32) -> bytes:
    """Derive a manifest key with the locked external-root HKDF contract.

    The v1.23 manifest defines labels ``embed/<id>`` and ``wrong/<id>``.
    RFC 5869's default all-zero SHA-256 salt is used when no salt is
    registered; the label is the HKDF ``info`` value.  This helper is kept
    separate from ``derived_key`` so legacy method runners retain their
    historical HMAC helper until they explicitly opt into the benchmark
    contract.
    """
    if len(master) != 32:
        raise ValueError("256-bit external root required")
    if not isinstance(label, str) or not label:
        raise ValueError("non-empty UTF-8 HKDF label required")
    if not (1 <= int(length) <= 255 * hashlib.sha256().digest_size):
        raise ValueError("invalid HKDF output length")
    salt = bytes(hashlib.sha256().digest_size)
    prk = hmac.new(salt, master, hashlib.sha256).digest()
    info = label.encode("utf-8")
    out, previous = bytearray(), b""
    for counter in range(1, (length + 31) // 32 + 1):
        previous = hmac.new(prk, previous + info + bytes([counter]), hashlib.sha256).digest()
        out.extend(previous)
    return bytes(out[:length])


def manifest_key(master: bytes, key_id: str) -> bytes:
    """Derive one key from a registered ``embed_*``/``wrong_*`` ID."""
    if key_id.startswith("embed_"):
        role = "embed"
    elif key_id.startswith("wrong_"):
        role = "wrong"
    else:
        raise ValueError(f"unregistered key id: {key_id}")
    return hkdf_sha256(master, f"{role}/{key_id}", 32)
