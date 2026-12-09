"""Frozen K1 numerical profiles; extraction never receives the truth message."""
import numpy as np
from k1_message_extensions_v1 import ticks
from watermark.benchmark.image_payload_v2 import ImageMessage, ZHANG
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.image_payload_v4 import NumericalImageAdaptation, HUANG, DCT

ZH='Zhang2011-lattice64-v1'
GO='Gort2017-lattice64-v1'
HU='Huang2009-lattice64-v1'
DC='DCT2010-lattice64-v1'
METHODS=(ZH,GO,HU,DC)


def instance(method,ids,training_std,quantum):
    if method==ZH:
        return ImageMessage(ZHANG,ids,group_multiplier=2,epsilon=1,min_digits=4)
    if method==GO:
        return CachedGort(ids,gamma=1,attribute_fraction=1,lsb_range=3,msb_range=3)
    if method in (HU,DC):
        return NumericalImageAdaptation(HUANG if method==HU else DCT,ids,
                                       tick_scales=np.asarray(training_std)/quantum)
    raise ValueError('Unregistered K1 numerical profile')


def embed(method,x,ids,key,payload,quantum,training_std):
    a=ticks(x,quantum);model=instance(method,ids,training_std,quantum)
    changed,side,diag=model.embed(a,key,payload)
    diag.update(selected_scalar_cells=diag['selected_cells'],candidate_scalar_cells=x.size,
                changed_tick_cells=int(np.count_nonzero(changed!=a)),
                original_information_bits=64,extra_ecc_crc=False,parameters=model.p,
                numeric_mapping='fixed training-SD lattice; stable public record IDs; no external projection')
    return changed*quantum,a*quantum,side,diag


def extract(method,received,ids,key,quantum,training_std,side):
    # A fresh instance prevents reuse of original-data positions or cluster assignments.
    return instance(method,ids,training_std,quantum).detect(ticks(received,quantum),key,side)
