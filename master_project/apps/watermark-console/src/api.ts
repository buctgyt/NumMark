export type FieldProfile={name:string;kind:string;missing:number;non_numeric:number;nonfinite:number;finite:number;integer:boolean;minimum:number|null;maximum:number|null;complete_numeric:boolean}
export type RegisteredDataset={id:string;name:string;sha256:string;version:string;row_count:number;column_count:number;size_bytes:number;fields:FieldProfile[];preview:string[][];created_at:string;transformations:string[]}
export type FieldRule={name:string;permission:'unknown'|'allow'|'protect';role:'attribute'|'id'|'target'|'time'|'coordinate';preserve_integer:boolean;max_abs_change:number|null;value_min?:number|null;value_max?:number|null}
export type PlanSpec={dataset_id:string;name:string;fields:FieldRule[];methods:{method:string;parameters:number[]}[];protection:{task:'message'|'presence'|'zero';message_bits:number;clean_ber_max:0;attacks:{attack:string;intensity_percent:number;ber_max:number}[]};utility:{nrmse_max:number|null;downstream_task:'none'|'classification'|'regression'|'scientific';target_column:string|null;feature_columns:string[];task_reference:string;task_loss_max:number|null};parent_plan_id:string|null}
export type PreflightStatus='pending_trial'|'blocked'|'needs_information'|'not_integrated'
export type PreflightCheck={code:string;status:PreflightStatus|'pass';reason:string;field:string|null}
export type PlannedCandidate={id:string;method:string;field:string|null;parameters:Record<string,number>;parameter_unit?:string;status:PreflightStatus;checks:PreflightCheck[];capacity:{available_cells:number;requested_bits:number;effective_capacity_bits:null}|null;metrics:null;execution_ready:false}
export type Catalog={version:string;execution_enabled:boolean;methods:{id:string;name:string;preflight_supported:boolean;parameter_label:string;parameter_unit:string;suggested_parameters:number[];implementation_note:string}[];sources:{path:string;sha256:string}[];notes:string[]}
export type SavedPlan={id:string;revision:number;created_at:string;record_sha256:string;kind:'candidate_plan';dataset:{id:string;name:string;sha256:string;version:string};spec:PlanSpec;global_checks:PreflightCheck[];candidates:PlannedCandidate[];method_summaries:{method:string;status:PreflightStatus;counts:Record<PreflightStatus,number>;candidate_count:number}[];pending_execution_requirements:string[];execution_enabled:boolean;experiments_run:0;metrics:null;catalog:Catalog;note:string}
export type PlanSummary={id:string;revision:number;name:string;created_at:string}
const base='/api/console/v1'
async function request<T>(path:string,options?:RequestInit):Promise<T>{
 const r=await fetch(base+path,{...options,headers:{'X-DataMark-Client':'console-v1',...options?.headers}})
 const type=r.headers.get('content-type')||''
 if(!type.includes('application/json'))throw new Error('未连接到 FastAPI 服务。请从 http://127.0.0.1:5188 打开，或使用已配置代理的开发服务。')
 const value=await r.json()
 if(!r.ok)throw new Error((value.detail||'请求失败')+(value.errors?'：'+value.errors.map((e:{field:string;message:string})=>e.field+' '+e.message).join('；'):''))
 return value as T
}
export const api={
 health:()=>request<{status:string;execution_enabled:boolean;robustness_enabled:boolean;utility_enabled:boolean}>('/health'),
 catalog:()=>request<Catalog>('/catalog'),
 datasets:()=>request<{datasets:RegisteredDataset[]}>('/datasets'),
 dataset:(id:string)=>request<RegisteredDataset>('/datasets/'+encodeURIComponent(id)),
 upload:(file:File)=>request<{dataset:RegisteredDataset;reused:boolean}>('/datasets?filename='+encodeURIComponent(file.name),{method:'POST',headers:{'Content-Type':'text/csv'},body:file}),
 save:(spec:PlanSpec)=>request<SavedPlan>('/plans',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(spec)}),
 plan:(id:string)=>request<SavedPlan>('/plans/'+encodeURIComponent(id)),
 plans:(id:string)=>request<{plans:PlanSummary[]}>('/datasets/'+encodeURIComponent(id)+'/plans'),
 exportUrl:(id:string)=>base+'/plans/'+encodeURIComponent(id)+'/export',
 executions:(id:string)=>request<{executions:ExecutionLink[]}>('/plans/'+encodeURIComponent(id)+'/executions'),
 execute:(plan_id:string,candidate_id:string,message:string,key:string)=>request<{record:ExecutionRecord;reused:boolean}>('/executions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({plan_id,candidate_id,message,key})}),
 assessmentUrl:(plan:string,id:string)=>base+'/plans/'+encodeURIComponent(plan)+'/executions/'+encodeURIComponent(id)+'/assessment',
 executionUrl:(id:string)=>base+'/executions/'+encodeURIComponent(id)+'/export',
 artifactUrl:(id:string,name:string)=>base+'/executions/'+encodeURIComponent(id)+'/artifacts/'+encodeURIComponent(name),
}
export function initialSpec(d:RegisteredDataset):PlanSpec{return {dataset_id:d.id,name:d.name+' 候选方案',fields:d.fields.map(f=>({name:f.name,permission:'unknown',role:'attribute',preserve_integer:f.kind==='integer',max_abs_change:null})),methods:[{method:'QIM',parameters:[1,2,5]},{method:'LSB',parameters:[1]}],protection:{task:'message',message_bits:64,clean_ber_max:0,attacks:[{attack:'update',intensity_percent:50,ber_max:0.01}]},utility:{nrmse_max:null,downstream_task:'none',target_column:null,feature_columns:[],task_reference:'',task_loss_max:null},parent_plan_id:null}}

export type ColumnMeasurement={field:string;finite_cells:number;changed_cells:number;changed_ratio:number|null;max_abs_change:number|null;mse:number|null;budget:number|null;integer_violations:number;permission:string;textual_cells_changed:number}
export type ExecutionRecord={id:string;status:'running'|'completed'|'failed'|'interrupted';phase:string;created_at:string;updated_at:string;method:string;field:string;parameters:Record<string,number>;origin_plan_id:string;record_sha256:string;condition_sha256:string;condition:{message_sha256:string;message_bits:number;key_sha256:string;executor_sources:Record<string,string>};protocol:string;metrics:{recovery:{ber:number;error_bits:number;erasure_bits:number;message_bits:number};distortion:{per_column:ColumnMeasurement[];constraints_passed:boolean;unchanged_other_fields:boolean;changed_cells:number;changed_ratio:number|null;violations:{code:string;field:string}[]}}|null;artifacts:{name:string;sha256:string;size_bytes:number}[];error:string|null;basic_checks_passed:boolean|null;overall_requirements:'not_evaluated';timings_seconds:Record<string,number>;extraction_context?:Record<string,unknown>}
export type ExecutionLink={candidate_id:string;record:ExecutionRecord;assessment:{plan_id:string;execution_id:string;distortion:NonNullable<ExecutionRecord['metrics']>['distortion'];basic_checks_passed:boolean;record_sha256:string}|null}

export type AttackRequirement={attack:string;intensity_percent:number;ber_max:number}
export type AttackPlan={id:string;plan_id:string;created_at:string;requirements:AttackRequirement[];fields:string[];donor:{id:string;name:string;sha256:string}|null;protocol:string;seed:number;row_count:number;definitions:Record<string,string>;historical_relation:string;sources:Record<string,string>;record_sha256:string}
export type AttackRun={id:string;status:string;metrics:{ber:number;error_bits:number;erasure_bits:number;message_bits:number}|null;error:string|null;artifacts:{name:string;sha256:string;size_bytes:number}[];selection_summary?:{original_rows:number;affected_rows:number;actual_fraction:number;remaining_rows:number}}
export type AttackCell=AttackRequirement&{ber:number|null;status:string;reason:string;record:AttackRun|null}
export type ProtectionRow={candidate:PlannedCandidate;execution_id:string|null;status:string;reason:string;conditions:AttackCell[];basic_checks_passed:boolean|null;clean_ber?:number|null}
export type ProtectionAssessment={attack_plan:AttackPlan;rows:ProtectionRow[];scope:string;record_sha256:string}
export const robustnessApi={
 plans:(plan:string)=>request<{plans:AttackPlan[]}>('/plans/'+encodeURIComponent(plan)+'/robustness-plans'),
 save:(plan_id:string,requirements:AttackRequirement[],donor_dataset_id:string|null)=>request<{plan:AttackPlan;reused:boolean}>('/robustness-plans',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({plan_id,requirements,donor_dataset_id})}),
 assessment:(id:string)=>request<ProtectionAssessment>('/robustness-plans/'+encodeURIComponent(id)),
 run:(id:string,execution_ids:string[])=>request<{submitted:{record:AttackRun;reused:boolean}[];skipped:{reason:string}[]}>('/robustness-plans/'+encodeURIComponent(id)+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({execution_ids})}),
 exportUrl:(id:string)=>base+'/robustness-plans/'+encodeURIComponent(id)+'/export',
 artifactUrl:(id:string,name:string)=>base+'/robustness-runs/'+encodeURIComponent(id)+'/artifacts/'+encodeURIComponent(name),
}

export type UtilityMetrics={mae:number;rmse:number;r2:number|null}
export type UtilityRecord={id:string;kind:'task'|'evaluation';status:string;error:string|null;condition:{model:string;features:string[];target:string;split:string;time_column:string|null;train_fraction:number;task_id?:string;execution_id?:string};metrics:{original:UtilityMetrics;watermarked?:UtilityMetrics;constant_baseline?:UtilityMetrics;baseline_qualified?:boolean;rmse_increase?:number;mae_increase?:number;prediction_delta_rmse?:number;evaluation_rows:number;changed_task_input_rows?:number;interpretation?:string}|null;artifacts:{name:string;sha256:string}[]}
export type JointRow={candidate:PlannedCandidate;execution_id:string|null;clean_ber:number|null;conditions:AttackCell[];utility:UtilityRecord|null;status:string;reason:string}
export type JointAssessment={task:UtilityRecord;rows:JointRow[];rmse_increase_max:number|null;scope:string}
export const utilityApi={
 records:(plan:string)=>request<{records:UtilityRecord[]}>('/plans/'+plan+'/utility-records'),
 task:(plan_id:string,model:string,train_fraction:number,split:string,time_column:string|null)=>request<{record:UtilityRecord;reused:boolean}>('/utility-tasks',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({plan_id,model,train_fraction,split,time_column})}),
 run:(plan:string,task:string,execution_ids:string[])=>request<{submitted:{record:UtilityRecord;reused:boolean}[]}>('/plans/'+plan+'/utility-tasks/'+task+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({execution_ids})}),
 joint:(plan:string,task:string,attack:string)=>request<JointAssessment>('/plans/'+plan+'/joint-assessment?'+new URLSearchParams({task_id:task,...(attack?{attack_plan_id:attack}:{})})),
 exportUrl:(plan:string,task:string,attack:string)=>base+'/plans/'+plan+'/joint-assessment/export?'+new URLSearchParams({task_id:task,...(attack?{attack_plan_id:attack}:{})}),
 artifactUrl:(id:string,name:string)=>base+'/utility-records/'+id+'/artifacts/'+name,
}
