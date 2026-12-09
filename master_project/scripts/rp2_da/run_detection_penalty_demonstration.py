"""One preregistered full-240-bit detection-penalty construction attempt.

Explicit user revision supersedes hard construction detection SOCs only.
The v1.81 file, dictionary, key, physical caps, detector, representation
thresholds and Original-only teacher panel remain unchanged.  This is a
separate demonstration revision, not a successful canonical TASK_OFF cell.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OLD = ROOT/'artifacts/rp2_da/development/feasibility/RP2_P2_CANONICAL_EMBED001_S70_TASKOFF'
PREP = OLD/'preparation/canonical_taskoff_s70'
DIC = OLD/'dictionary/taskoff_s70_v1'
DET = OLD/'detection_soc_compressed/taskoff_s70_v1'
OUT = ROOT/'artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1'
TRAIN = ROOT/'data/processed/oisst_train_original.nc'
CAP = 64*1024**3
WALL = 21600
PROFILE = 'RP2_DETECTION_PENALTY_DEMONSTRATION_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''): h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value): return None
    return value


def write(name,value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(value),indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)


def read(path): return json.loads(Path(path).read_text())


def progress(value):
    print(json.dumps(clean(value)),flush=True)


def worker():
    start = time.monotonic()
    stage = 'runtime'
    calls = 0
    inputs = {}
    candidate = False
    def verify(path,expected=None):
        value = sha(path)
        if expected and value!=expected: raise ValueError(f'Input changed: {path.name}')
        inputs[str(path.relative_to(ROOT))] = value
    try:
        from src.watermark.rp2_da.preparation import establish_resources,observe_runtime,apply_policy_and_bind
        from src.watermark.rp2_da.phase2_guard import CudaDeterministicPolicy,LockIdentity,OutputPathAllowlist
        limits = establish_resources()
        policy = CudaDeterministicPolicy()
        runtime,versions,torch = observe_runtime(policy)
        device_record = apply_policy_and_bind(torch,runtime,policy,0,
                            requested_uuid='0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c')
        # Reuse identity checks, not canonical TASK_OFF authorization labels:
        # the present user instruction explicitly authorizes a new formulation.
        OutputPathAllowlist().require(str(OUT.relative_to(ROOT)))
        lock = LockIdentity()
        for name,expected in ((lock.scientific_lock_id,lock.scientific_lock_sha256),
                              (lock.execution_lock_id,lock.execution_lock_sha256),
                              (lock.runtime_record_id,lock.runtime_record_sha256)):
            verify(ROOT/'docs'/(name+'.md'),expected)
        import numpy as np
        from scipy import linalg,optimize
        device = torch.device('cuda:0')
        if versions['scipy']!='1.18.1': raise ValueError('SciPy identity mismatch')
        for path in (Path(__file__),ROOT/'src/watermark/rp2_da/detection_penalty.py',
                     ROOT/'src/watermark/rp2_da/penalty_candidate_gates.py'):
            verify(path)
        dic = read(DIC/'dictionary_instance_manifest.json')
        verify(DIC/'dictionary_instance_manifest.json','54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd')
        verify(DIC/'carrier_operator.npz',dic['operator']['table_sha256'])
        verify(OLD/'dependency_closure/taskoff_s70_v1/key_binding.json',
               'd221340df93f757b7feca5599bf69e003c78f03f77248c4ac2157b20480ec86a')
        binding = read(OLD/'dependency_closure/taskoff_s70_v1/key_binding.json')
        if binding['status']!='VERIFIED' or binding['key_id']!='embed_001': raise ValueError('Unverified key')
        for name,expected in dic['support_identity']['basis_references'].items():
            verify(PREP/name,expected)
        pm = read(PREP/'preparation_manifest.json')
        if pm['preparation_status']!='COMPLETE' or pm['test_access']: raise ValueError('Invalid preparation')
        for name in ('input_mean','input_std','target_mean','target_std','train_sensor_observations',
                     'B_pseudoinverse','Z','U300','Sigma300','V300','train_anomalies'):
            verify(PREP/(name+'.npy'),pm['files'][name+'.npy']['sha256'])
        for seed in range(90,95):
            verify(PREP/f'teacher_{seed}.pt',pm['files'][f'teacher_{seed}.pt']['sha256'])
        dc = read(DET/'checkpoint_record.json')
        for name in ('R_all.npy','beta_all.npy','equivalence_validation.json'):
            verify(DET/name,dc['files'][name]['sha256'])
        if read(DET/'equivalence_validation.json')['status']!='PASS': raise ValueError('Affine equivalence failed')
        gram_path = OLD/'objective/taskoff_s70_exact_gram_v1/gram_matrix.npy'
        verify(gram_path,'8b1565dad7c09dfd7cac66ed39c7fb04674bba9a8324a2856cffb5671966c072')
        registration = {
            'revision_id':PROFILE,'frozen_before_optimization':True,
            'registered_at_utc':datetime.now(timezone.utc).isoformat(),
            'authority':'Explicit user construction-formulation revision: hard detection SOC -> exact normalized-score squared hinge penalty',
            'parent_lock':'RP2_PreImplementation_Lock_v1.81','parent_lock_modified':False,
            'canonical_TASK_OFF_evidence_replaced':False,'canonical_FULL_RP2_DA_profile':False,
            'support':{'N':44219,'M':1670,'P':832},'key':'embed_001','seed':70,
            'coded_bits':list(range(240)),'payload':'0x4f49535354563231; existing 64+16 CRC; repetition 3',
            'dictionary_dimension':480,'dictionary_changed':False,
            'margin_definition':'m_j*c_j.T*h_j(T+Dz)/(sqrt(n_j)*||h_j(T+Dz)||_2)',
            'eta_j':.05,'L_D':'sum_j max(0,eta_j-margin_j)^2','lambda_D':1.,
            'lambda_D_rationale':'Unit weight on the sum of 240 squared normalized-score deficits; fixed before this attempt, with no outcome-based sweep.',
            'task_weights':{'Y':1.,'Q':1.,'J':1.},'lambda_E':.01,
            'energy_denominator':44219*1670*.001941739**2,
            'teacher_seeds':[90,91,92,93,94],'teacher_scope':'full Original Train, frozen; no training',
            'optimizer':{'name':'scipy.optimize.minimize/SLSQP','version':'1.18.1','dtype':'float64',
                         'maxiter':500,'ftol':1e-12,'initial_coefficients':'zero',
                         'objective_jacobian':'analytic/autograd float64','attempts':1,'fallback':False},
            'coordinate_preconditioning':'w=chol(D.T D/(N*M*RMS_cap^2)).T*z; invertible; dictionary unchanged',
            'in_optimizer_constraints':['RMS <= 0.001941739','dictionary structural representation'],
            'final_hard_gates':['blind ID exact','CRC','coded BER=0','aggregate z>=5','strict nondegeneracy',
                                'Dproj<=1e-10','Dsv<=1e-8','Dspec<=5e-4','CPQR/kernel',
                                '||R+Delta||_2<=sigma300-0.1','RMS<=0.001941739','max_abs<=0.01',
                                'float64 readback mask/land/coordinate/time identity'],
            'soft_target_is_final_hard_gate':False,
            'changed_scientific_semantics':['per-bit 0.05 construction SOC becomes penalty target'],
            'other_acceptance_thresholds_changed':False,'trust_ball_used':False,
            'final_gate_failure_policy':'record failure; no lambda tuning, coefficient rescale, clipping, key/subset change or retry',
            'test_access':False,'downstream_campaign':False,'limits':limits,
            'runtime_versions':versions,'device':device_record,'input_sha256':inputs}
        write('formulation_revision.json',registration)
        registration_sha = sha(OUT/'formulation_revision.json')
        progress({'stage':'preregistration','revision':PROFILE,'bits':240,'lambda_D':1.,'task_weights':[1,1,1]})
        from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
        from src.watermark.rp2_da.detection_penalty import sensor_dictionary,validate_sensor_map,task_grams,NormalizedPenaltyObjective
        operator = CanonicalDictionaryOperator.from_table(PREP,DIC/'carrier_operator.npz')
        K = np.load(gram_path,allow_pickle=False)
        factor = linalg.cholesky(K/(44219*1670*.001941739**2),lower=False)
        inverse = linalg.solve_triangular(factor,np.eye(480),lower=False)
        if np.linalg.norm(factor@inverse-np.eye(480))>1e-10: raise ValueError('Energy transform validation failed')
        np.save(OUT/'energy_coordinate_inverse.npy',inverse,allow_pickle=False)
        stage = 'sensor_dictionary'
        response = sensor_dictionary(operator,lambda done,total:progress({'stage':stage,'done':done,'total':total}))
        sensor_check = validate_sensor_map(operator,response)
        write('sensor_restriction_validation.json',sensor_check)
        stage = 'fixed_teacher_directional_derivatives'
        grams,report = task_grams(PREP,response,inverse,torch,device,progress=progress)
        del response
        for name,value in grams.items(): np.save(OUT/f'task_Gram_{name}.npy',value,allow_pickle=False)
        write('task_objective_validation.json',report)
        R = np.load(DET/'R_all.npy',mmap_mode='r',allow_pickle=False)
        beta = np.load(DET/'beta_all.npy',mmap_mode='r',allow_pickle=False)
        bm = read(OLD/'detection_affine_map/taskoff_s70_v1/bit_metadata.json')
        counts = np.array([x['total_count'] for x in bm['bit_slices']],dtype=np.float64)
        obj = NormalizedPenaltyObjective(R,beta,counts,inverse,grams,torch,device,lambda_D=1.,eta=.05)
        check_x = np.where(np.arange(480)%2,1.,-1.)*.01/np.sqrt(480)
        v = (np.arange(480)%7-3).astype(np.float64); v/=np.linalg.norm(v)
        val,g = obj(check_x); eps=1e-5
        numerical = (obj(check_x+eps*v)[0]-obj(check_x-eps*v)[0])/(2*eps)
        analytic = float(g@v)
        error = abs(numerical-analytic)/max(abs(numerical),abs(analytic),1e-10)
        if error>1e-5: raise ValueError('Exact objective gradient validation failed')
        write('objective_gradient_validation.json',{'status':'PASS','analytic':analytic,
              'finite_difference_for_validation':numerical,'relative_error':error,'lambda_D':1.})
        stage = 'optimization'
        if sha(OUT/'formulation_revision.json')!=registration_sha: raise ValueError('Registration changed')
        write('optimizer_invocation.json',{'calls':1,'formulation_revision_sha256':registration_sha,'automatic_retry':False})
        calls = 1
        trace = []
        def callback(x):
            values = {'iteration':len(trace)+1,'coefficient_norm':float(np.linalg.norm(x)),**obj.last}
            trace.append(values)
            if len(trace)%10==0 or len(trace)==1: progress({'stage':'optimization',**values})
        result = optimize.minimize(obj,np.zeros(480),method='SLSQP',jac=True,
                   constraints=[{'type':'ineq','fun':lambda x:1.-float(x@x),'jac':lambda x:-2*x}],
                   callback=callback,options={'maxiter':500,'ftol':1e-12,'disp':False})
        value,gradient = obj(result.x)
        z = inverse@result.x
        np.save(OUT/'coefficients_z.npy',z,allow_pickle=False)
        np.save(OUT/'energy_coordinates_w.npy',result.x,allow_pickle=False)
        optimization = {'success':bool(result.success),'status':int(result.status),'message':str(result.message),
                        'iterations':int(result.nit),'function_evaluations':int(result.nfev),
                        'objective':value,'terms':obj.last,'RMS_constraint_slack':1.-float(result.x@result.x),
                        'gradient_norm':float(np.linalg.norm(gradient)),'solver_calls':calls,'lambda_D':1.,
                        'global_optimality_claim':False,'fallback':False,'trace':trace}
        write('optimization_results.json',optimization)
        progress({'stage':'optimization_complete','success':optimization['success'],'terms':obj.last})
        stage = 'candidate_and_readback'
        # Only the single returned point is ever materialized.  All read-back
        # gates run even if one fails; they do not trigger another optimization.
        delta = operator.apply(z)
        from src.watermark.rp2_da.penalty_candidate_gates import serialize_candidate,representation_gates,physical_gates
        original,tw,read_delta,serialization = serialize_candidate(TRAIN,delta,PREP,OUT)
        candidate = True
        cached_host = np.load(PREP/'train_anomalies.npy',mmap_mode='r')+np.load(PREP/'train_mean.npy')[:,None]
        host_error = float(np.max(np.abs(cached_host-original)))
        del cached_host,delta
        if host_error>1e-10: raise ValueError('Original preparation versus source decode mismatch')
        stage = 'blind_detection'
        completed = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--blind-check'],check=False)
        if completed.returncode: raise RuntimeError('Independent blind detection worker failed')
        detection = read(OUT/'detection_results.json')
        progress({'stage':'blind_detection','status':detection['status'],'coded_BER':detection['coded_BER'],
                  'z_score':detection['z_score'],'payload_match':detection['payload_match'],'CRC':detection['crc_pass']})
        stage = 'representation_and_physical_gates'
        representation = representation_gates(original,tw,read_delta,PREP,torch,device,progress=progress)
        physical = physical_gates(read_delta)
        write('representation_results.json',representation)
        write('physical_results.json',physical)
        if detection['status']!='PASS': state='DETECTION_GATE_FAIL'
        elif representation['status']!='PASS': state='REPRESENTATION_GATE_FAIL'
        elif physical['status']!='PASS' or serialization['status']!='PASS': state='SERIALIZATION_CAP_OVERFLOW'
        elif not result.success: state='SOLVER_NOT_CONVERGED'
        else: state='FEASIBLE_VERIFIED'
        record = {'revision_id':PROFILE,'feasibility_state':state,'candidate_generated':True,
                  'candidate_files':{'Delta':'Delta.npy','Tw':'Tw.nc','Tw_ocean':'Tw_ocean.npy'},
                  'detection':detection,'representation':representation,'physical':physical,'serialization':serialization,
                  'optimization':{k:v for k,v in optimization.items() if k!='trace'},
                  'formulation_revision_sha256':registration_sha,'Original_preparation_readback_error':host_error,
                  'lambda_D':1.,'optimization_attempts':1,'parameter_retuning':False,
                  'canonical_v1_81_feasibility_claim':False,'scientific_effectiveness_claim':False,
                  'test_access':False,'validation_confirmation_workflow':False,'downstream_evaluation':False}
        write('feasibility_record.json',record)
        if state!='FEASIBLE_VERIFIED': write('failure_record.json',record)
        progress({'stage':'complete','feasibility_state':state,'candidate_generated':candidate,
                  'detection':detection['status'],'representation':representation['status'],'physical':physical})
    except BaseException as exc:
        record={'revision_id':PROFILE,'feasibility_state':'DATA_CONTRACT_MISMATCH' if calls==0 else 'SOLVER_NOT_CONVERGED',
                'stage':stage,'reason':f'{type(exc).__name__}: {exc}','optimizer_calls':calls,
                'candidate_generated':candidate,'test_access':False,'parameter_retuning':False}
        write('failure_record.json',record)
        write('feasibility_record.json',record)
        progress(record)
        raise
    finally:
        signal.alarm(0)
        unchanged = {path:sha(ROOT/path)==expected for path,expected in inputs.items()}
        write('checkpoint_record.json',{'revision_id':PROFILE,'stage':stage,'optimizer_calls':calls,
              'candidate_generated':candidate,'input_sha256':inputs,'protected_inputs_unchanged':unchanged,
              'elapsed_seconds':time.monotonic()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              'test_access':False,'lock_v1_81_modified':False})


def main():
    os.umask(0o077)
    if sys.argv[1:]==['--worker']:
        worker(); return
    if sys.argv[1:]==['--blind-check']:
        from src.watermark.rp2_da.penalty_candidate_gates import blind_detection
        blind_detection(OUT/'Tw.nc',OUT/'public_support_schedule.npz',ROOT/'keys/watermark_v1.key',OUT/'detection_results.json')
        return
    if sys.argv[1:]: raise ValueError('No alternate lambda, seed, subset, or retries')
    OUT.mkdir(parents=True,exist_ok=False,mode=0o700)
    env=dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[name]='1'
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    env['PYTHONDONTWRITEBYTECODE']='1'
    start=time.monotonic()
    child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker'],env=env,start_new_session=True)
    peak=0; reason=None
    while child.poll() is None:
        try:
            lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
            values={line.split(':')[0]:int(line.split()[1])*1024 for line in lines if line.startswith(('VmRSS:','VmHWM:'))}
            peak=max(peak,values.get('VmRSS',0),values.get('VmHWM',0))
            if peak>CAP or time.monotonic()-start>WALL:
                reason='resource_limit'
                os.killpg(child.pid,signal.SIGKILL); break
        except FileNotFoundError: pass
        time.sleep(.5)
    code=child.wait()
    write('resource_record.json',{'peak_rss_bytes':peak,'wall_seconds':time.monotonic()-start,
          'rss_cap_bytes':CAP,'wall_cap_seconds':WALL,'exit_code':code,'limit_reason':reason})
    if code: raise SystemExit(code)


if __name__=='__main__': main()
