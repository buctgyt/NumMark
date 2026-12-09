"""GADEW side-information transport: deterministic Huffman, then RSA.

Paper leaves RSA padding/key size unspecified: this version uses RSA-2048
OAEP/SHA-256 via OpenSSL, independent encrypted blocks, no added CRC or ECC.
"""
import collections
import heapq
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path


def _codes(lengths):
    codes, code, previous = {}, 0, 0
    for symbol, length in sorted(lengths.items(), key=lambda p: (p[1], p[0])):
        code <<= length - previous
        codes[symbol] = format(code, f'0{length}b')
        code += 1
        previous = length
    return codes


def huffman_encode(raw):
    if not raw:
        raise ValueError('empty side information')
    counter = collections.Counter(raw)
    heap = [(count, symbol, symbol) for symbol, count in counter.items()]
    heapq.heapify(heap)
    serial = 256
    while len(heap) > 1:
        left, right = heapq.heappop(heap), heapq.heappop(heap)
        heapq.heappush(heap, (left[0]+right[0], serial, (left[2], right[2])))
        serial += 1
    lengths = {}

    def walk(node, depth):
        if isinstance(node, int):
            lengths[node] = max(depth, 1)
        else:
            walk(node[0], depth+1)
            walk(node[1], depth+1)
    walk(heap[0][2], 0)
    codes = _codes(lengths)
    bits = ''.join(codes[b] for b in raw)
    padded = bits + '0' * (-len(bits) % 8)
    packed = bytes(int(padded[i:i+8], 2) for i in range(0, len(padded), 8))
    header = json.dumps(dict(size=len(raw), bits=len(bits), lengths=lengths), separators=(',', ':')).encode()
    return struct.pack('>I', len(header)) + header + packed


def huffman_decode(blob):
    if len(blob) < 4:
        raise ValueError('truncated Huffman header')
    size = struct.unpack('>I', blob[:4])[0]
    if size > len(blob)-4:
        raise ValueError('truncated Huffman header')
    header = json.loads(blob[4:4+size])
    if not (0 < header['size'] <= 10_000_000):
        raise ValueError('invalid decoded length')
    lengths = {int(k): int(v) for k, v in header['lengths'].items()}
    if any(not 0 <= k <= 255 or not 1 <= v <= 255 for k, v in lengths.items()):
        raise ValueError('invalid Huffman alphabet')
    codes = {v: k for k, v in _codes(lengths).items()}
    bits = ''.join(format(b, '08b') for b in blob[4+size:])
    if not (0 <= len(bits)-header['bits'] < 8):
        raise ValueError('incorrect payload length')
    out, pending = bytearray(), ''
    for bit in bits[:header['bits']]:
        pending += bit
        if pending in codes:
            out.append(codes[pending])
            pending = ''
    if pending or len(out) != header['size']:
        raise ValueError('invalid Huffman payload')
    return bytes(out)


def protect(side, public_key):
    raw = json.dumps(side, sort_keys=True, separators=(',', ':')).encode()
    compressed = huffman_encode(raw)
    blocks = [_rsa(compressed[i:i+190], public_key, True) for i in range(0, len(compressed), 190)]
    if any(len(b) != 256 for b in blocks):
        raise ValueError('RSA key must be 2048 bits for this registered transport')
    return b'GDW1' + b''.join(blocks)


def unprotect(blob, private_key):
    if not blob.startswith(b'GDW1') or not blob[4:] or (len(blob)-4) % 256:
        raise ValueError('invalid GADEW encrypted envelope')
    compressed = b''.join(_rsa(blob[i:i+256], private_key, False) for i in range(4, len(blob), 256))
    return json.loads(huffman_decode(compressed))


def _rsa(raw, key_path, encrypt):
    executable = shutil.which('openssl')
    if executable is None:
        raise RuntimeError('OpenSSL required for native RSA side-information transport')
    command = [executable, 'pkeyutl', '-encrypt' if encrypt else '-decrypt',
               '-inkey', str(Path(key_path).resolve())]
    if encrypt:
        command.append('-pubin')
    command += ['-pkeyopt', 'rsa_padding_mode:oaep', '-pkeyopt', 'rsa_oaep_md:sha256',
                '-pkeyopt', 'rsa_mgf1_md:sha256']
    result = subprocess.run(command, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError('RSA side-information operation failed')
    return result.stdout
