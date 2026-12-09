"""Read-only first-version selection guide. It never runs a watermark algorithm.
A recommendation is an evidence-based candidate, not a guarantee for new data.
"""
import argparse,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=ROOT/'configs/rp1/selection_guide_v1/protocol.json'
def select(request):
 allowed={'dataset','function','allow_modify','information_bits','max_ber','operation','maximum_side_json_bytes','maximum_total_auxiliary_bytes','maximum_runtime_seconds','task_limits','tolerance_source'}
 unknown=set(request)-allowed
 if unknown:return dict(status='unsupported_requirements',unsupported_fields=sorted(unknown),reason='Unrecognized constraints are not silently ignored.')
 p=json.loads(PROTOCOL.read_text());dataset=request['dataset'];function=request.get('function','message')
 base=dict(request=request,rule_version=p['version'],comparison_scope='existing implementation profiles, not all algorithms or new data prediction',
   task_tolerances_are_user_requirements_or_explicit_hypotheses=True,cost_status='same-configuration controlled cost not established; no cost-based ranking',
   recommendation_meaning='candidate requiring verification on actual input; see observed counterexamples')
 table=list(csv.DictReader((ROOT/'reports/rp1_full_comparison_audit_v1/all_combinations.csv').open(encoding='utf-8-sig')))
 if function!='message' or dataset not in ['D04','D24']:
  candidates=[dict(method=x['method'],status=x['status'],function=x['function'],reference_access=x.get('reference_access',''),source_records=x['source_records'])
   for x in table if x['dataset']==dataset and x['function']==function]
  return dict(base,status='inventory_only_no_validated_choice_rule',registered_candidates=candidates,
   reason='Use the corresponding functionality and comparison-group protocol; message BER cannot rank zero/presence/fingerprint methods or unaligned input groups.')
 if request.get('allow_modify') is not True or request.get('information_bits')!=64:
  return dict(base,status='no_supported_contract',recommendations=[],reason='These profiles require modified numerical data and64 information bits. Zero-watermark requires a separate registered verification goal.')
 if request.get('maximum_total_auxiliary_bytes') is not None or request.get('maximum_runtime_seconds') is not None:
  return dict(base,status='insufficient_evidence',recommendations=[],reason='Full auxiliary-state or matched runtime budgets cannot be inferred from side.json bytes or historical timing at different configurations.')
 operation=request.get('operation','none');limits=request.get('task_limits',{})
 required=['f1_loss_pp'] if dataset=='D24' else ['mhw_fraction','dhw_rmse']
 if set(limits)-set(required):return dict(base,status='unsupported_requirements',unsupported_task_limits=sorted(set(limits)-set(required)))
 if any(k not in limits for k in required):return dict(base,status='requirements_incomplete',required_task_limits=required)
 pool=[x for x in p['profiles'] if x['dataset']==dataset];audit=[]
 for x in pool:
  reasons=[]
  if x['ber']>request.get('max_ber',0):reasons.append('historical_message_error_exceeds_requirement')
  if not x['constraint']:reasons.append('historical_field_or_budget_check_failed')
  cap=request.get('maximum_side_json_bytes')
  if cap is not None and x['side_bytes']>cap:reasons.append('side_json_bytes_exceed_requirement')
  if operation=='shuffle_rows_keep_ids':known=x['method']=='ATBaM-adapted' and x['parameter']=='1'
  elif operation=='rewrite_ids_keep_rows':known=x['method']=='QIM' and x['parameter'] in ['2','10']
  else:known=operation=='none'
  if not known:reasons.append('receiver_operation_not_supported_by_current_evidence')
  if dataset=='D24':
   if x['f1_loss_pp']>limits['f1_loss_pp']+1e-12:reasons.append('historical_f1_loss_exceeds_requirement')
  else:
   if x['mhw_changed_fraction']>limits['mhw_fraction']+1e-12:reasons.append('historical_event_change_exceeds_requirement')
   if x['dhw_rmse']>limits['dhw_rmse']+1e-12:reasons.append('historical_dhw_change_exceeds_requirement')
  audit.append(dict(configuration=x['id'],eligible=not reasons,reasons=reasons,historical_profile=x))
 eligible=[x for x in audit if x['eligible']];best=min((x['historical_profile']['nrmse'] for x in eligible),default=None)
 selected=[x['configuration'] for x in eligible if x['historical_profile']['nrmse']==best]
 evidence=[]
 for conf in selected:
  m,v=conf.rsplit('/',1)
  for path in sorted((ROOT/'results/rp1_selection_guide_v1/execution'/dataset/m/v).glob('*/record.json')):
   r=json.loads(path.read_text());pos=r['positive'] if operation=='none' else next((t['positive'] for t in r['operations'] if t['operation']==operation),None)
   evidence.append(dict(configuration=conf,input=r['input'],operation=operation,ber=pos['message_ber'] if pos else None,task=r['task'],source_record=str(path.relative_to(ROOT))))
 return dict(base,status='historical_candidates_with_confirmation_evidence' if selected else 'abstain',recommendations=selected,all_eligible=[x['configuration'] for x in eligible],
   comparisons=audit,forward_evidence=evidence,warning='Forward results are disclosed, not used to retroactively change frozen v1 choices. ATBaM/1 has a known one-bit recovery error on confirm_B.')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);ap.add_argument('--output');a=ap.parse_args()
 result=select(json.loads(Path(a.request).read_text()));text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
 if a.output:Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(text)
 else:print(text)
