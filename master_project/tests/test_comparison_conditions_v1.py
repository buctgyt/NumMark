"""Protocol-level tests for nonoverlap, matching and genuine reuse."""
import numpy as np
from scripts.rp1 import comparison_conditions_v1 as run


def test_messages_preserve_weight_and_distinct_negative():
    for ones in (20,32,44):
        for kind in ('random','structured'):
            bits=run.message(kind,ones,('test',ones))
            assert bits.shape==(64,) and int(bits.sum())==ones
            np.testing.assert_array_equal(bits,run.message(kind,ones,('test',ones)))
            wrong=run.wrong_message(kind,bits,'validation',0,0)
            assert wrong.sum()==ones and not np.array_equal(bits,wrong)


def test_structured_foreground_is_connected():
    bits=run.message('structured',32,('connected',));cells=set(np.flatnonzero(bits));seen={min(cells)}
    while True:
        next_seen=seen|{v for v in cells if any(abs(v//8-u//8)+abs(v%8-u%8)==1 for u in seen)}
        if next_seen==seen:break
        seen=next_seen
    assert seen==cells


def test_scale_nesting_never_consumes_original_negative():
    for phase in run.old.base.PHASES:
        cs=[run.context('D24',phase,s) for s in run.SIZES]
        for a,b in zip(cs,cs[1:]):
            assert set(a['idx'])<set(b['idx']) and set(a['neg'])<set(b['neg'])
        assert not set(cs[-1]['idx'])&set(cs[-1]['neg'])
        original=run.old.context('D24',phase)
        np.testing.assert_array_equal(original['idx'],cs[0]['idx'])
        np.testing.assert_array_equal(original['neg'],cs[0]['neg'])
        for c in cs:
            assert np.all(c['a']['split'][c['idx']]==run.old.base.PHASES[phase])
            np.testing.assert_array_equal(c['budget'],original['budget'])


def test_old_positive_payload_and_key_do_not_depend_on_size():
    for phase in run.old.base.PHASES:
        for j in range(run.REPEATS[phase]):
            r=run.read(run.old.location('D24',run.old.methods.ZHOU,phase,j)/'record.json')
            assert np.packbits(run.payload_bits('D24',phase,j)).tobytes().hex()==r['payload_hex']
            assert run.old.seed('D24',phase,j,'key').hex()==r['key_hex']
