import numpy as np
from .common import ROOT
from watermark.payload import encode_payload,decode_scores,crc16_ccitt_false

def frame(payload):
    if not isinstance(payload,bytes) or len(payload)!=8: raise ValueError('payload must be 8 bytes')
    return encode_payload(int.from_bytes(payload,'big'))

def result(scores):
    scores=np.asarray(scores,dtype=np.float64)
    if scores.shape!=(240,) or not np.all(np.isfinite(scores)): raise ValueError('invalid coded scores')
    d=decode_scores(scores)
    return {'coded_scores':scores.tolist(),'coded_bits':d['coded_bits'].tolist(),
            'decoded_frame_bits':d['uncoded_bits'].tolist(),'payload_hex':d['dataset_id_hex'],
            'crc_pass':bool(d['crc_pass']),'accept':bool(d['crc_pass']),
            'score':float(np.mean(np.abs(scores))),'score_name':'mean_abs_bit_score',
            'z_score':None,'z_reason':'no calibrated unknown-payload null distribution in MVP'}

def evaluate(d,payload):
    uncoded,coded=frame(payload)
    cb=np.asarray(d['coded_bits']);ub=np.asarray(d['decoded_frame_bits'])
    return {'coded_BER':float(np.mean(cb!=coded)), 'payload_BER':float(np.mean(ub[:64]!=uncoded[:64])),
            'frame_BER':float(np.mean(ub!=uncoded)), 'payload_recovered':bool(np.array_equal(ub[:64],uncoded[:64]))}
