"""Software fixtures for domain constraints and versioned settings; no research conditions."""
import json
import numpy as np
import pytest
from pydantic import ValidationError
from watermark.system.console_api.schemas import FieldRule, ExecutionSpec
from watermark.system.console_api.measurement import measure
from watermark.system.console_api import shehab_codec_v2 as v2
from watermark.system.console_api.storage import InputError


def test_range_validation_and_unchanged_outside_value():
    with pytest.raises(ValidationError):FieldRule(name='x',value_min=2,value_max=1)
    rule=FieldRule(name='x',permission='allow',max_abs_change=.1,value_min=0,value_max=1).model_dump()
    m=measure(b'x\n-0.01\n',b'x\n-0.01\n',[rule],'x')
    assert not m['constraints_passed'] and m['per_column'][0]['range_violations']==1


def test_range_distinct_from_budget():
    rule=FieldRule(name='x',permission='allow',max_abs_change=.05,value_min=0,value_max=1).model_dump()
    m=measure(b'x\n0.02\n',b'x\n-0.03\n',[rule],'x')
    assert m['per_column'][0]['max_abs_change']==.05
    assert [x['code'] for x in m['violations']]==['value_interval']


def test_solver_profile_requires_task():
    base=dict(plan_id='p_'+'0'*32,candidate_id='c_'+'0'*16,message='01',key='fixture-key')
    with pytest.raises(ValidationError):ExecutionSpec(**base,shehab_profile='training_sd')
    with pytest.raises(ValidationError):ExecutionSpec(**base,scale_task_id='u_'+'0'*32)


def test_scale_uses_training_rows_only(monkeypatch):
    class Fake:
        def __init__(self,store):pass
        def run(self,i):return dict(kind='task',status='completed',record_sha256='taskhash',condition=dict(dataset=dict(sha256='datahash'),features=['x']))
        def artifact(self,*a):return json.dumps(dict(training_rows=[0,1])).encode()
    monkeypatch.setattr('watermark.system.console_api.utility_storage.UtilityStore',Fake)
    s=v2.settings(None,'task',b'id,x\n1,0\n2,2\n3,9999\n','x','datahash')
    assert s['training_sd']==1 and s['alpha_f']==8 and s['training_rows']==2


def fake_core(monkeypatch,exceed=False):
    real=v2.legacy.core()
    def embed(pk,x,payload,key,lower,upper,profile,**kw):
        assert np.allclose(lower,[-.02,-.05]) and np.allclose(upper,[.05,.01])
        assert profile['alpha_f']==54
        y=x+lower
        if exceed:y[0]=-.1
        return y,dict(T_star=.5,m=128,c=.75,minimum=10,payload_length=2),dict(partitions=[],threshold_fit={})
    real.embed=embed;monkeypatch.setattr(v2.legacy,'core',lambda:real)


def test_box_passed_to_solver_and_exact_output(monkeypatch):
    fake_core(monkeypatch)
    out,context,diagnostics=v2.encode(b'id,x\n1,0.02\n2,0.99\n',field='x',strength=.05,message='01',key='fixture-key',id_field='id',value_min=0,value_max=1,solver_settings=dict(alpha_f=54))
    assert context['protocol']==v2.PROTOCOL and '0.94' in out.decode()
    assert diagnostics['threshold_refitted_after_serialization'] is False


def test_large_infeasibility_is_not_repaired(monkeypatch):
    fake_core(monkeypatch,True)
    with pytest.raises(InputError,match='越过精确可行域'):
        v2.encode(b'id,x\n1,0.02\n2,0.99\n',field='x',strength=.05,message='01',key='fixture-key',id_field='id',value_min=0,value_max=1,solver_settings=dict(alpha_f=54))
