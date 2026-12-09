"""Query observed evidence; does not predict unseen inputs or run experiments."""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/rp1_selection_guide_v2'

def rows(name):return list(csv.DictReader((REPORT/name).open(encoding='utf-8-sig')))
def n(x):
    try:
        f=float(x);return f if math.isfinite(f) else None
    except (ValueError,TypeError):return None

def select(req):
    known={'dataset','goal','task_metric','max_task_loss','information_bits','max_ber','allow_original_information','require_secret_key','max_side_json_bytes','max_embed_ms','max_detect_ms','attack','scientific_limits'}
    unknown=set(req)-known
    if unknown:raise ValueError('Unsupported request fields: '+','.join(sorted(unknown)))
    goal=req.get('goal','native_verification')
    if goal not in ['native_verification','provided_message','zero_integrity','zero_source']:raise ValueError('Unsupported goal')
    if req.get('dataset') not in {r['dataset'] for r in rows('all_method_dataset_evidence.csv')}:raise ValueError('Dataset outside registered evidence')
    for k in ['max_task_loss','max_ber','max_side_json_bytes','max_embed_ms','max_detect_ms']:
        if k in req and (n(req[k]) is None or n(req[k])<0):raise ValueError(k+' must be finite and nonnegative')
    if 'max_ber' in req and n(req['max_ber'])>1:raise ValueError('max_ber must be a fraction between 0 and 1')
    if 'information_bits' in req and (n(req['information_bits']) is None or n(req['information_bits'])<=0 or n(req['information_bits'])%1):raise ValueError('information_bits must be a positive integer')
    caps={r['method']:r for r in rows('method_function_audit.csv')}
    if goal.startswith('zero_'):
        desired='integrity' if goal=='zero_integrity' else 'source_verification';out=[]
        for r in rows('zero_scenarios.csv'):
            if r['dataset']!=req['dataset'] or r['purpose']!=desired:continue
            reasons=[]
            if 'degenera' in r['status']:reasons.append('当前编码退化，不作为可用核验候选')
            if r['input_unchanged']!='True':reasons.append('输入未修改证据缺失或未评价')
            if r['same_accepted_all']!='True':reasons.append('原值核验不满足或缺失')
            if r['known_other_accept']=='True':reasons.append('存在不同内容被接受的历史反例')
            if req.get('attack'):reasons.append('当前零水印协议不执行鲁棒性筛选')
            unsupported=set(req)-{'dataset','goal','attack'}
            if unsupported:reasons.append('零水印查询未实现这些限制的自动筛选：'+','.join(sorted(unsupported)))
            # Registration scope and known feature collisions remain visible even on an original self-match.
            reasons.append('仍需按具体核验目标核对特征碰撞及登记范围；不自动推荐')
            out.append(dict(method=r['method'],status='conditional_evidence_only',reasons=reasons,evidence=r))
        return dict(request=req,scope='数值零水印独立协议；不以输入不变宣称核验可靠',candidates=out,automatic_recommendation=False)
    if not req.get('task_metric') or 'max_task_loss' not in req:raise ValueError('Specify task_metric and max_task_loss in its registered unit')
    if goal=='provided_message' and 'information_bits' not in req:raise ValueError('Specify required information_bits')
    out=[];groups=defaultdict(list)
    for r in rows('all_method_dataset_evidence.csv'):
        if r['dataset']!=req['dataset'] or r['function']=='zero':continue
        reason=[];missing=[]
        if int(r['native_records'])==0:missing.append('当前组合尚未评价')
        elif goal=='native_verification' and r['native_accept_all']!='True':reason.append('所存凭据未全部通过其冻结核验规则')
        if goal=='provided_message':
            if r['payload_mode']!='provided_payload':reason.append('没有独立指定消息接口；不表示无法检测水印')
            elif n(r['information_bits'])!=n(req['information_bits']):reason.append('已测消息量不匹配')
            if r['payload_mode']=='provided_payload' and (n(r['ber_max']) is None or n(r['ber_max'])>req.get('max_ber',0)):reason.append('消息BER超过要求或无结果')
        if r['constraints_all']!='True':reason.append('字段/预算不满足或未验证')
        if r['task_metric']!=req['task_metric']:missing.append('任务指标或评分范围不匹配')
        if n(r['loss_max']) is None:missing.append('缺任务变化')
        elif max(0,float(r['loss_max']))>req['max_task_loss']+1e-15:reason.append('任务变化超过指定容差')
        if req.get('allow_original_information') is False and r['reference_access']!='no_original_reference':reason.append('需要原始数据或其派生信息')
        if req.get('require_secret_key') and caps[r['method']]['application_goal']=='public_provenance':reason.append('当前接口使用公开标识/参考，非秘密凭据')
        if 'max_side_json_bytes' in req:
            vals=json.loads(r['auxiliary_bytes'] or '[]')
            if not vals:missing.append('缺该配置辅助JSON字节数')
            elif max(vals)>req['max_side_json_bytes']:reason.append('辅助JSON超过上限（不含其他共享信息）')
        if 'max_embed_ms' in req or 'max_detect_ms' in req:missing.append('规模成本来自独立配置；不能作为本成品计时')
        if req.get('attack'):missing.append('攻击来自独立Forest配置；不能移作当前成品攻击证据')
        if req.get('scientific_limits'):missing.append('科学指标需要逐项确认同成品、同单位与评分范围；本查询未自动合并')
        status='excluded' if reason else 'evidence_insufficient' if missing else 'observed_candidate'
        item=dict(method=r['method'],status=status,reasons=reason,missing_evidence=missing,
            comparison_group=r['verification_condition_group'] if goal=='native_verification' else r['condition_group'],
            information_bits=r['information_bits'],coded_bits=r['coded_bits'],reference_access=r['reference_access'],
            native_accept_all=r['native_accept_all']=='True',native_margin_min=n(r['native_margin_min']),message_ber_max=n(r['ber_max']),nrmse=n(r['nrmse_mean']),
            worst_task_change=n(r['loss_max']),loss_unit=r['loss_unit'],auxiliary_bytes=r['auxiliary_bytes'],
            receiver_requirements=r['receiver_requirements'],implementation_limits=r['implementation_limits'],
            historical_correctness_concern=r['historical_correctness_concern']=='True',
            recommendation_level='待实际输入核验的候选；历史正确性问题见附录' if r['historical_correctness_concern']=='True' else '已有输入支持的候选；不保证新输入',
            source_records=json.loads(r['source_records'] or '[]'),cost_evidence='reports/rp1_selection_guide_v2/cost_profiles.csv',
            robustness_evidence='reports/rp1_selection_guide_v2/robustness_native.csv')
        out.append(item)
        if status=='observed_candidate':groups[item['comparison_group']].append(item['method'])
    supported=defaultdict(list);conditional=defaultdict(list)
    for item in out:
        if item['status']=='observed_candidate':
            target=conditional if item['historical_correctness_concern'] else supported
            target[item['comparison_group']].append(item['method'])
    return dict(request=req,candidate_groups=dict(groups),without_known_correctness_concern=dict(supported),conditional_due_to_existing_concerns=dict(conditional),all_method_decisions=out,
        interpretation='组内筛选，组间分别报告；不同消息量/编码冗余继续显示；不按原生分数跨方法排序',
        independent_validation='本查询是已有输入的回顾性筛选，尚未证明v2优于简单策略')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--output');a=p.parse_args()
    result=select(json.loads(Path(a.request).read_text()));text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if a.output:Path(a.output).write_text(text)
    else:print(text)
