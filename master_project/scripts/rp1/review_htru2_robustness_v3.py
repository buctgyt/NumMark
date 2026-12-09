"""Read-only audit of saved HTRU2 results; never call an experiment or decoder.

Only metadata schedules are reconstructed to inspect identity stability. Saved
message outputs are scored independently; no new extraction/attack is executed.
"""
import csv
import hashlib
import hmac
import html
import json
import os
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'reports/rp1_robustness_20261115_v1'
BASE = ROOT / 'reports/rp1_htru2_robustness_20261115_v2'
OUT = ROOT / 'reports/rp1_htru2_robustness_review_20261115_v3'
SEEN = {}
CHECKS = []


def rel(p):
    return str(Path(p).relative_to(ROOT))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    p = Path(p)
    SEEN[rel(p)] = sha(p)
    return json.loads(p.read_text())


def array(p):
    SEEN[rel(p)] = sha(p)
    return np.load(p, allow_pickle=False)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def check(value, label):
    CHECKS.append({'check': label, 'passed': bool(value)})
    if not value:
        raise AssertionError(label)


def label(method):
    for suffix in ['-lattice64-v1', '-lattice64', '-k1-v7', '-k1-v8', '-k1-v9']:
        method = method.replace(suffix, '')
    return method


def table(rows):
    if not rows:
        return '<p>无。</p>'
    esc = lambda x: html.escape(str(x))
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + esc(k) + '</th>' for k in rows[0]) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in r.values()) + '</tr>' for r in rows) + '</tbody></table></div>'


def link(path, text):
    return '<a href="' + html.escape(os.path.relpath(path, OUT), quote=True) + '">' + html.escape(text) + '</a>'


def write_sheet(wb, name, rows):
    ws = wb.create_sheet(name)
    ws.append(list(rows[0]))
    for r in rows:
        ws.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in r.values()])
    ws.freeze_panes = 'B2'
    ws.auto_filter.ref = ws.dimensions
    for j, k in enumerate(rows[0], 1):
        ws.column_dimensions[get_column_letter(j)].width = 48 if any(w in k for w in ['解释', '依据', '信息', '判断', '处理', '证据']) else 23
    for row in ws:
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            cell.font = Font(name='微软雅黑', size=11, bold=cell.row == 1)
            if cell.row == 1:
                cell.fill = PatternFill('solid', fgColor='E8EFF5')
        ws.row_dimensions[row[0].row].height = 60 if row[0].row > 1 else 34


MECHANISMS = {
    'Li-T': ('稳定记录ID决定选列、取位和消息位置；剩余记录继续为原消息位投票。', '密钥、记录ID、字段顺序与格距；无独立辅助文件。'),
    'QIM-grouped64-v2': ('全部候选单元按哈希排序后均分64组；删除后重新均分会改变原消息位置。', '密钥、ID、字段与格距；当前未保存原分组表。'),
    'ATBaM': ('固定字段按ID映射消息位置；投票后执行原生逆Arnold恢复。', '密钥、记录ID、固定字段、格距和Arnold轮数。'),
    'Li2005': ('按稳定ID选列和消息位；严格多数判决，平票擦除。', '密钥、记录ID、字段顺序、格距与原参数。'),
    'Gort2017': ('稳定ID定位候选单元；数值高位影响选位，低位承载消息。', '密钥、记录ID、字段顺序、格距；空辅助JSON。'),
    'Huang2009': ('接收端重新聚类，并按现有簇大小分配消息段；删除会改变簇和消息对应。', '4个原始初始中心向量、密钥、ID、尺度；含部分原始数值。'),
    'DCT2010': ('保持224个哈希组；组内剩余记录重新排列进8×8矩阵，DCT系数随之改变。', '原分组数224、密钥、ID与格距；组内槽位未固定。'),
    'WATERMILL': ('原配对的两个成员都在、且符合互补位规则时才投票。', '原配对、位位置及公开ID映射；不含原始数值。'),
    'Farfoura-PEE': ('原资格单元按固定哈希映射64位；只减少缺失单元的票。', '资格位置表、预测/分组参数及公开ID映射；不含原始数值。'),
    'GAHSW': ('同记录真实属性对按原分组、预测器和峰值提取；跳过记录不投票。', '逐记录选列/跳过信息、预测器、峰值、salt及公开ID映射。'),
    'HGW': ('记录ID和字段生成稳定PK，峰值载体为对应消息位投票。', '预测器、峰值参数、碰撞符号、数值范围及稳定PK。'),
    'NSHGW': ('消息组按当前数组长度生成置乱；删除后原载体会被分到其他消息位。', '预测器、峰值/空槽参数、原范围；当前未保存原分组表。'),
    'SDHSW': ('保留原置乱和双层恢复；缺少邻行的预测方块不投票。', '原形状、层记录、峰值、组边界及公开ID映射。'),
    'Hu2009': ('稳定ID映射消息位，原生投票与密钥流恢复保持不变。', '密钥、记录ID、字段与格距；空辅助JSON。'),
    'SelfID': ('数值高位决定32位消息位置，低位提供消息及原生校验。', '表示约定与原生校验参数；不保存逐位置映射。'),
    'CuiXu2020': ('从当前数据计算32位分组统计特征，再与登记掩码异或。', '32位特征掩码、字段和登记元数据；本次原特征全0，掩码等于消息。'),
    'Zhao2024-RSD': ('数值转为字符序列；长度须与登记证书一致，之后才能解码。', '轻微改动的原数值字符序列证书，含近原值等价信息。'),
    'SCPW': ('同记录属性与PK定位多条消息位，采用原生投票；平票按固定原生随机规则判决。', '优化后的密钥、位定位/小数表示参数与稳定PK。'),
    'PhiMark': ('数值字符串参与哈希分区和特征构造，各分区提取后投票。', '固定公开源码、逐列分区参数、登记码；原登记凭据不随攻击更新。'),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SEEN[rel(Path(__file__))] = sha(__file__)
    sources = read(BASE / 'sources.json')
    data = read(BASE / 'main_results.json')
    plans = read(OLD / 'datasets/htru2/attacks.json')
    plans = {(p['kind'], p['level']): p for p in plans}
    meta = read(OLD / 'datasets/htru2/metadata.json')
    noise = array(OLD / 'datasets/htru2/noise.npy')
    mask = array(OLD / 'datasets/htru2/attack_mask.npy')
    attack_levels = {'delete_random': [.1, .3, .5, .7, .9], 'noise': [.001, .002, .005, .01, .02, .05, .1], 'quantization': [.001, .002, .005, .01, .02, .05, .1]}
    attack_names = {'delete_random': '随机删除', 'noise': '高斯噪声', 'quantization': '量化舍入'}
    expected = np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:8], dtype=np.uint8))
    key = hashlib.sha256(b'K1-utility-20261114/key').digest()
    check(len(data) == 380 and len(sources) == 19, '380条记录／19种实现')
    check(len({(r['method'], r['attack'], r['level']) for r in data}) == 380, '条件唯一')
    frozen = {}
    for root in [BASE, OLD]:
        for p, h in read(root / 'run_manifest.json')['files'].items():
            check(p not in frozen or frozen[p] == h, '冻结清单一致:' + p)
            frozen[p] = h
    for p, h in frozen.items():
        check(sha(ROOT / p) == h, '冻结文件未变:' + p)
    # Load-only comparisons against recorded attack recipes. These arrays are
    # not submitted to a receiver or saved as new attack conditions.
    native_detail = []
    roster = []
    full = []
    all_results = {}
    notes = {}
    length_audit = []
    for src in sources:
        m = src['method']; short = label(m); p = ROOT / src['source']
        baseline = read(p / 'result.json')
        rows = [r for r in data if r['method'] == m]
        check(len(rows) == 20, '每方法19攻击+1基线:' + m)
        check(src['eligible'] and src['baseline']['errors'] == 0 and src['embedding_complete'], '前置检查:' + m)
        side_path = next((p / f for f in ['extraction_side.json', 'side.json', 'receiver_certificate.json'] if (p / f).exists()), None)
        side = read(side_path) if side_path else {}
        ident_path = BASE / 'receivers' / m / 'identity.json'
        identity = read(ident_path) if ident_path.exists() else None
        if (p / 'carrier.npz').exists():
            with array(p / 'carrier.npz') as z:
                carrier = z['x'].copy()
        else:
            carrier_path = p / 'watermarked/carrier.csv'; SEEN[rel(carrier_path)] = sha(carrier_path)
            with carrier_path.open() as f:
                reader = csv.DictReader(f)
                carrier = np.array([[float(t[k]) for k in meta['features']] for t in reader])
        check(carrier.shape == (3580, 8), '原载体形状:' + m)
        current = {}
        for r in rows:
            result = read(ROOT / r['source'])
            rec = result['recovery']; bits = np.asarray(rec['extracted_bits'])
            check(rec == r['recovery'], '汇总与原评分一致:' + r['source'])
            check(bits.shape == (src['bits'],) and np.isin(bits, [-1, 0, 1]).all(), '原信息位输出:' + r['source'])
            errors = int((bits != expected[:src['bits']]).sum())
            check(errors == rec['errors'] and rec['ber'] == errors / src['bits'] and int((bits == -1).sum()) == rec['erasures_counted_as_errors'], '独立BER算术:' + r['source'])
            current[(r['attack'], r['level'])] = rec
            if r['attack'] == 'baseline':
                continue
            check(r['level'] in attack_levels[r['attack']], '仅主比较梯度:' + r['source'])
            check(result['status'] == 'completed', '真实完成:' + r['source'])
            plan = plans[(r['attack'], r['level'])]
            ap = ROOT / r['source']; ap = ap.parent
            attacked = array(ap / 'attacked.npy')
            check(SEEN[rel(ap / 'attacked.npy')] == result['attacked_sha256'], '攻击文件哈希:' + r['source'])
            if r['attack'] == 'delete_random':
                check(np.array_equal(attacked, carrier[plan['rows']]), '删行且剩余数值不变:' + r['source'])
            else:
                check(attacked.shape == carrier.shape and np.array_equal(attacked[~mask], carrier[~mask]), '未攻击字段不变:' + r['source'])
                scale = np.broadcast_to(np.asarray(meta['sd']), carrier.shape)
                v = r['level']
                target = carrier[mask] + v * scale[mask] * noise[mask] if r['attack'] == 'noise' else v * scale[mask] * np.rint(carrier[mask] / (v * scale[mask]))
                check(np.array_equal(attacked[mask], target), '攻击与冻结公式一致:' + r['source'])
            if short == 'Zhao2024-RSD':
                columns = [meta['features'].index(c) for c in baseline['mutable_columns']]
                length = sum(len(format(float(v), '.17g')) for v in attacked[:, columns].flat)
                check(length != side['length'] and rec['erasures_counted_as_errors'] == 32, 'RSD字符长度门控:' + r['source'])
                length_audit.append({'攻击': attack_names[r['attack']], '强度': r['level'], '登记字符数': side['length'], '接收字符数': length, '最终擦除位': 32, '证据': r['source']})
            flag = '分组错位，删除结果仅作实现诊断' if short in ['QIM-grouped64-v2', 'NSHGW'] and r['attack'] == 'delete_random' else ('全0特征，稳定性分数不作鉴别力结论' if short == 'CuiXu2020' else '按当前登记实现解释')
            full.append({'算法': short, '实现版本': m, '类型': '零水印' if src['zero'] else '修改型', '信息位数': src['bits'], '攻击': attack_names[r['attack']], '强度': r['level'], '误码数': errors, '最终擦除位': rec['erasures_counted_as_errors'], 'BER': rec['ber'], '解释状态': flag, '证据': r['source']})
            nf = ap / 'native.json'
            if nf.exists():
                native = read(nf); votes = np.asarray(native['votes']); totals = votes.sum(1)
                check(votes.shape == (64, 2) and (votes >= 0).all(), '保存票矩阵:' + r['source'])
                predicted = np.where(votes[:, 0] == votes[:, 1], -1, (votes[:, 1] > votes[:, 0]).astype(int))
                check(predicted.tolist() == native['bits'] == rec['extracted_bits'], '票矩阵与保存判决一致:' + r['source'])
                native_detail.append({'算法': short, '删除比例': r['level'], '剩余记录': len(attacked), '有效票数': int(totals.sum()), '有票位数': int((totals > 0).sum()), '无票位数': int((totals == 0).sum()), '有票平票位数': int(((totals > 0) & (votes[:, 0] == votes[:, 1])).sum()), '冲突票位数': int(((votes[:, 0] > 0) & (votes[:, 1] > 0)).sum()), '每位最少票': int(totals.min()), '每位最多票': int(totals.max()), 'BER': rec['ber'], '证据': rel(nf)})
        all_results[m] = current
        emb = baseline.get('embedding', {})
        before = {'Li-T': '3580个单元（每记录一处）', 'QIM-grouped64-v2': '21480个候选单元／64组', 'ATBaM': '3580个单元', 'Li2005': '3580个单元', 'Gort2017': '14463个单元', 'Huang2009': '3580个单元／4个簇', 'DCT2010': '3580个单元／224个变换组', 'WATERMILL': '392个配对', 'Farfoura-PEE': '3858个资格单元', 'GAHSW': str(sum(b['peak_carriers'] for b in emb.get('blocks', []))) + '个峰值载体', 'HGW': '21480个候选单元；有效票数未保存', 'NSHGW': '21480个候选单元／64组；有效票数未保存', 'SDHSW': '1790对原始行；460个重复位槽', 'Hu2009': '3580个单元', 'SelfID': '21480个候选单元／32位', 'CuiXu2020': '3580个统计取值／32位特征', 'Zhao2024-RSD': '332504个数值字符／128包', 'SCPW': '3580条记录；每组3位、末组1位', 'PhiMark': '476个登记分区'}[short]
        d90 = next((r for r in native_detail if r['算法'] == short and r['删除比例'] == .9), None)
        after = f"{d90['有效票数']}票；{d90['有票位数']}/64位有票" if d90 else {'Li-T': '358个单元（每记录一处）', 'ATBaM': '358个单元', 'Li2005': '358个单元', 'Hu2009': '358个单元', 'QIM-grouped64-v2': '2148个单元；按剩余数据重分组', 'NSHGW': '2148个候选单元；按剩余长度重分组', 'SelfID': '2148个候选单元', 'CuiXu2020': '358个统计取值；特征改变6位', 'Zhao2024-RSD': '字符数改变；32位全部擦除', 'SCPW': '358条记录；逐位投票数未保存', 'PhiMark': '登记仍为476分区；攻击后非空数未保存'}.get(short, '358条记录；攻击后有效票数未保存')
        no_votes = str(d90['无票位数']) if d90 else '未保存逐位票数，不能由擦除数反推'
        mechanism, auxiliary = MECHANISMS[short]
        status = '删除定位需修正' if short in ['QIM-grouped64-v2', 'NSHGW'] else ('全0特征，解释受限' if short == 'CuiXu2020' else ('动态聚类／组内位置敏感' if short in ['Huang2009', 'DCT2010'] else '当前实现结果可解释'))
        roster.append({'算法': short, '实现版本': m, '类型': '零水印' if src['zero'] else '修改型', '信息位数': src['bits'], '删除前载体或结构': before, '删90%后载体或结构': after, '删90%后无票位数': no_votes, '删90%后最终擦除位': current[('delete_random', .9)]['erasures_counted_as_errors'], '机制解释': mechanism, '辅助信息': auxiliary, '专用辅助文件字节': side_path.stat().st_size if side_path else 0, '公开ID映射字节': ident_path.stat().st_size if identity else 0, '审查判断': status, '证据': src['source'] + '/result.json'})
        if short == 'CuiXu2020':
            feature = np.bitwise_xor(np.array(side['mask']), np.array(src['baseline']['extracted_bits']))
            check(np.all(feature == 0) and side['diagnostics']['one_fraction'] == 0, 'CuiXu登记特征确为全0')
            notes['cuixu'] = {'original_feature': feature.tolist(), 'mask_equals_payload': True, 'zero_feature_attack_conditions': sum(np.array_equal(v['extracted_bits'], src['baseline']['extracted_bits']) for (a, l), v in current.items() if a != 'baseline'), 'total_attack_conditions': 19, 'evidence': rel(side_path)}

    # Inspect only identity->message-group schedules, without using carrier
    # values or decoding any information bits.
    raw_ids = np.asarray(meta['ids'])
    ids = np.array(['htru2/' + str(v) for v in raw_ids])
    qsrc = next(s for s in sources if s['method'] == 'QIM-grouped64-v2')
    qcols = read(ROOT / qsrc['source'] / 'result.json')['mutable_columns']
    def qim_schedule(public_ids):
        cells = sorted((hmac.new(key, b'K1-QIM/position/' + f'htru2/S1|{rid}|{col}'.encode(), hashlib.sha256).digest(), str(rid), col) for rid in public_ids for col in qcols)
        result = {}
        for g, ix in enumerate(np.array_split(np.arange(len(cells)), 64)):
            for k in ix:
                result[cells[k][1:]] = g
        return result
    qfull = qim_schedule(ids)
    nseed = int.from_bytes(hashlib.sha256(key + b'coverage2/NSHGW/groups').digest()[:8], 'little')
    def ns_schedule(public_ids):
        ordered = sorted(map(str, public_ids)); groups = np.random.default_rng(nseed).permutation(np.arange(len(ordered) * 6) % 64)
        return {(rid, j): int(groups[i * 6 + j]) for i, rid in enumerate(ordered) for j in range(6)}
    nfull = ns_schedule(ids)
    drift = []
    for v in attack_levels['delete_random']:
        remaining = ids[plans[('delete_random', v)]['rows']]
        for method, full_map, short_map in [('QIM-grouped64-v2', qfull, qim_schedule(remaining)), ('NSHGW', nfull, ns_schedule(remaining))]:
            changed = sum(full_map[k] != g for k, g in short_map.items())
            check(changed > 0, '删除后消息位置错位:' + method + ':' + str(v))
            drift.append({'算法': method, '删除比例': v, '剩余候选单元': len(short_map), '消息组发生变化的单元': changed, '错位比例': changed / len(short_map), '操作': '只重建ID分组，不读取数值、不提取消息'})

    summary = []
    matrix = []
    for src in sources:
        m = src['method']; short = label(m); current = all_results[m]
        for attack, levels in attack_levels.items():
            values = [current[(attack, v)]['ber'] for v in levels]
            zero_levels = [v for v, b in zip(levels, values) if b == 0]
            nonzero = [v for v, b in zip(levels, values) if b != 0]
            decreases = any(b < a for a, b in zip(values, values[1:]))
            summary.append({'算法': short, '类型': '零水印' if src['zero'] else '修改型', '信息位数': src['bits'], '攻击': attack_names[attack], 'BER为0的已测强度': '、'.join(f'{v*100:g}%' if attack == 'delete_random' else f'{v:g}' for v in zero_levels) or '无', '首次出现误码的已测强度': (f'{nonzero[0]*100:g}%' if attack == 'delete_random' else f'{nonzero[0]:g}') if nonzero else '已测范围未出现', '最强档BER': values[-1], 'BER随强度有下降': '有，查看完整曲线' if decreases else '无', '解释状态': '删除分组错位，暂不用于算法抗删除排名' if short in ['QIM-grouped64-v2', 'NSHGW'] and attack == 'delete_random' else ('特征全0，不能单凭BER判定可靠保护' if short == 'CuiXu2020' else '当前实现、固定条件')})
        matrix.append({'算法': short, '类型': '零水印' if src['zero'] else '修改型', '位数': src['bits'], **{f'删{v*100:g}%': current[('delete_random', v)]['ber'] for v in attack_levels['delete_random']}, '使用结论': '仅实现诊断' if short in ['QIM-grouped64-v2', 'NSHGW'] else ('特征退化单列' if short == 'CuiXu2020' else '当前实现结果')})

    findings = [
        {'问题': 'QIM／NSHGW删除后消息组错位', '判断': '确认存在定位问题；这10项删除评分保留为实现诊断，不用于算法抗删除排名。噪声和量化维度不受这一删行问题影响。', '后续处理': '先规定保持原ID到消息位对应的接收规则，再按单次执行约定单独决定如何验证；本轮不修正或重跑。', '依据': 'scripts/rp1/k1_qim_grouped_v2.py:schedule；src/watermark/benchmark/coverage2_methods.py:groups/detect；mapping_drift.json'},
        {'问题': 'CuiXu2020原始特征全0', '判断': '掩码与消息相同；18/19攻击条件的恢复输出未变，只能说明该32位特征未变，不能据此认定鉴别力强。', '后续处理': '列为零水印特征退化案例；不与其他方法合成可靠性优劣结论。本轮不新增误接受指标或实验。', '依据': 'feature_and_length_audit.json；原注册extraction_side.json'},
        {'问题': 'Huang／DCT删除改变内部结构', '判断': 'Huang重建簇及消息段，DCT重排组内槽位；误码既有载体减少，也有结构变化。当前分数描述这些登记适配。', '后续处理': '保留为结构敏感案例；不要写成所有聚类或DCT水印都不抗删除。', '依据': 'src/watermark/benchmark/image_payload_v4.py:_cluster_positions/_dct_groups'},
        {'问题': 'Zhao2024-RSD在所有攻击下BER=1', '判断': '19项接收字符长度都不等于登记长度，触发原生全擦除返回；32位按误码计入，评分没有异常。', '后续处理': '说明这是当前字符表示与长度检查的限制，不笼统归因为编码不抗攻击。', '依据': 'feature_and_length_audit.json；src/watermark/benchmark/zero_rsd_v1.py:extract_sequence'},
        {'问题': '多数旧条件没有保存投票明细', '判断': '4种新增删除接收器有20份票矩阵；其余75项删除结果只有最终信息位与擦除数，不能把擦除数全叫无票位数。', '后续处理': '本轮据实标明；后续获授权的新实验统一保存原生票数/分组诊断，不为补日志重跑旧条件。', '依据': 'deletion_votes.json；逐条件保存文件'},
        {'问题': '强度相同不代表改动规模相同', '判断': 'alpha=0.01是预算设置；格距、有效载体、原生冗余与辅助信息不同。抗删除表现不能直接推出整体用途或保护最优。', '后续处理': '结论按攻击分别写，32/64位和修改型/零水印分别展示。', '依据': 'method_review.json；固定源配置'},
    ]
    conclusions = [
        {'攻击': '随机删除', '已有结论': '删90%后7种64位修改型完整恢复：Li-T、ATBaM、Li2005、Gort2017、Farfoura-PEE、Hu2009、SCPW。32位SelfID和零水印PhiMark也为0，分别列示。', '关键解释': 'Farfoura仍有375票覆盖64位；WATERMILL仅4对完整载体。QIM与NSHGW的删除定位问题单列。'},
        {'攻击': '高斯噪声', '已有结论': '在已测档位中，QIM保持BER=0至0.005，0.01首次非零；Farfoura和SCPW在0.001即非零。', '关键解释': '删除不改剩余数值，噪声直接扰动承载位。CuiXu2020全0分数伴随特征退化，不能作为强保护结论。'},
        {'攻击': '量化舍入', '已有结论': 'QIM在0.01仍为0，0.02非零，0.05又为0；Li2005在0.01为0，0.02为63/64。', '关键解释': '舍入步长与嵌入格距的对齐会改变判决；曲线非单调，保留逐档值，不用单一阈值概括。'},
    ]
    check(len(full) == 361 and len(native_detail) == 20 and len(summary) == 57, '交付行数')
    check(notes['cuixu']['zero_feature_attack_conditions'] == 18, 'CuiXu18项特征保持不变')
    for path in ['scripts/rp1/k1_qim_grouped_v2.py', 'src/watermark/benchmark/coverage2_methods.py', 'src/watermark/benchmark/image_payload_v4.py', 'src/watermark/benchmark/zero_rsd_v1.py', 'src/watermark/benchmark/zero_numeric_v2.py', 'scripts/rp1/htru2_deletion_receivers_v2.py', 'scripts/rp1/robustness_single_config_v1.py']:
        SEEN[path] = sha(ROOT / path)
    dump('method_review.json', roster)
    dump('deletion_votes.json', native_detail)
    dump('mapping_drift.json', drift)
    dump('feature_and_length_audit.json', {'cuixu': notes['cuixu'], 'zhao': length_audit})
    dump('attack_summary.json', summary)
    dump('attack_details.json', full)
    dump('findings.json', findings)
    dump('display_summary.json', {'summary': conclusions, 'findings': findings, 'deletion': matrix, 'methods': 19, 'attack_scores': 361, 'baseline_references': 19, 'deletion_diagnostic_scores': 10, 'new_experiments': 0})
    # All 11 statistical interpretation items checked, without imposing repeat
    # runs or significance tests on the user's single-condition BER design.
    scan = [
        ('辛普森悖论', '分攻击、类型和消息长度展示，不跨组计算总体优劣。'), ('生态谬误', '结果限定为HTRU2固定条件，不外推所有数据。'),
        ('选择偏差', '19种来自无攻击通过的候选；分母明确，不声称覆盖全部算法。'), ('碰撞变量偏差', '无回归控制或因果模型；不适用。'),
        ('基率忽视', 'BER不是所有权检出率或误接受概率。'), ('回归均值', '无重复前后采样，不作改善概率结论。'),
        ('幸存者偏差', '保留误码、擦除和定位问题，不删掉负面条件。'), ('多重寻找', '全部361分数展示，不只选BER=0的点。'),
        ('分析分叉', '固定算法参数，排除极端档按用户既定范围；原结果不变。'), ('相关当因果', '代码路径解释与实测计数分开；没有新实验验证的修正不宣称有效。'),
        ('反向因果', '先固定载体、后施加攻击；不作观测相关推断。')]
    dump('interpretation_checks.json', [{'项目': a, '检查': b} for a, b in scan])
    wb = Workbook(); wb.remove(wb.active)
    for name, rows in [('结论', conclusions), ('问题与处理', findings), ('删除BER', matrix), ('逐算法审查', roster), ('删除投票证据', native_detail), ('三类攻击摘要', summary), ('361项攻击分数', full), ('分组错位', drift), ('RSD长度检查', length_audit)]:
        write_sheet(wb, name, rows)
    wb.save(OUT / 'HTRU2_鲁棒性审查与汇总.xlsx')
    with (OUT / 'HTRU2_鲁棒性审查明细.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=full[0]); w.writeheader(); w.writerows(full)
    body = '<h1>HTRU2鲁棒性：结果审查与汇总</h1><p class="lead">19种实现、361项攻击评分已审查。本轮没有新增实验。删除结果有两项定位问题需要处理；Farfoura的高删除恢复有载体证据；CuiXu2020的全0特征需要单列解释。</p>'
    body += '<p>范围：HTRU2的3580条评价记录；16种修改型、3种零水印。每算法一套固定配置，修改型α=0.01；32位与64位分开读。消息、密钥、攻击随机源和数据版本沿用冻结登记，单条件一次。这里评价水印提取，不运行分类任务。</p>'
    body += '<p>' + link(OUT / 'HTRU2_鲁棒性审查与汇总.xlsx', '下载Excel') + ' · ' + link(OUT / 'HTRU2_鲁棒性审查明细.csv', '逐条件CSV') + ' · ' + link(OUT / 'verification.json', '只读核查记录') + '</p>'
    body += '<h2>先看结论</h2>' + table(conclusions)
    body += '<h2>需要处理的问题</h2>' + table(findings)
    body += '<h2>随机删除：完整保留每档分数</h2><p>删除10%、30%、50%、70%、90%，分别保留3222、2506、1790、1074、358条。仅删除记录，ID与剩余数值不变。QIM、NSHGW的五档结果保留为实现诊断。</p>'
    for typ, bits in [('修改型', 64), ('修改型', 32), ('零水印', 32)]:
        body += f'<h3>{typ} · {bits}位</h3>' + table([r for r in matrix if r['类型'] == typ and r['位数'] == bits])
    body += '<h2>为什么删除90%后表现相差很大</h2>' + table([r for r in native_detail if r['删除比例'] == .9])
    body += '<p>3858个Farfoura资格单元中剩375个，64位每位仍有2—14票且没有冲突；WATERMILL原有392对，剩4对，只覆盖4位。GAHSW原峰值载体509个，剩47票覆盖33位；SDHSW剩24对完整原始行，8个有效投票覆盖8位。票数、配对数、记录数含义不同，不相加排名。</p>'
    body += '<p>四个删除接收器使用同一份65985字节的公开ID映射，可共用；另有各自配对、资格表或预测参数。其余方法的旧攻击记录未保存逐位票数，表中明确写出缺项。原生擦除包含无票、平票或恢复规则无法判决；不能全部解释成无票。</p>'
    body += '<details><summary>19种方法：载体、辅助信息和解释范围</summary>' + table(roster) + '<p>辅助字节按保存的专用JSON计，ID映射另列；这不是全部通信或存储成本，不含共用密钥、字段与尺度配置。候选单元数也不等于有效投票数。</p></details>'
    body += '<h2>噪声与量化：先看逐档变化</h2><p>噪声标准差、量化步长分别等于表中强度乘原训练字段标准差；七档为0.001、0.002、0.005、0.01、0.02、0.05、0.1。只作用于登记可修改字段。首次非零是已测点，不是算法理论阈值；曲线连线仅辅助阅读。</p>'
    body += table([r for r in summary if r['攻击'] != '随机删除'])
    body += '<details open><summary>三类攻击曲线（标注定位问题与特征退化）</summary>'
    for attack, title in attack_names.items():
        for kind, typ in [('modified', '修改型'), ('zero', '零水印')]:
            body += f'<h3>{title} · {typ}</h3><img src="figures/{attack}_{kind}.png" alt="{title}{typ}BER曲线"><p><a href="figures/{attack}_{kind}.pdf">下载PDF</a></p>'
    body += '</details><details><summary>定位问题的直接证据</summary>' + table(drift) + '<p>只计算保存ID与字段的消息组归属，没有重新读取载体位、调用提取器或生成新BER。</p></details>'
    body += '<details><summary>证据与核查方法</summary><p>逐项核对保存结果、原始信息位分母、擦除计误码、攻击数组、冻结公式、五档删除子集及冻结文件哈希。操作为ANALYZED（保存产物与源码审查）；不声称本轮重新复现实验。11项解释检查已覆盖，不进行显著性检验或重复实验成功率估计。</p>'
    for name in ['source_manifest.json', 'verification.json', 'interpretation_checks.json', 'deletion_votes.json', 'feature_and_length_audit.json', 'attack_details.json']:
        body += '<p>' + link(OUT / name, name) + '</p>'
    body += '<p>' + link(BASE / 'HTRU2_鲁棒性主比较.html', '原始主比较与冻结结果') + '</p></details>'
    body += '<h2>下一步</h2><p>先修正QIM与NSHGW的删除定位设计；CuiXu2020的全0特征单列为适用性问题。修正方案与验证方式明确后再决定新实验，不直接沿用当前删除结果作排名，也不为补票数日志重跑旧条件。容量实验另行安排。</p>'
    css = 'body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#23313e;background:#f4f6f8;margin:0}main{max-width:1450px;margin:auto;padding:28px}h1,h2,h3{color:#111}.lead{background:#eaf2f7;padding:20px;font-size:19px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:16px 0}th,td{border:1px solid #d7dfe6;padding:9px;vertical-align:top;min-width:65px;max-width:400px;overflow-wrap:anywhere}th{background:#eaf0f5}details{padding:16px;margin:20px 0;background:white}summary{cursor:pointer;font-weight:bold}img{max-width:100%}a{color:#175c8e}@media print{main{padding:0}details:not([open]){display:none}}'
    (OUT / 'HTRU2_鲁棒性审查与汇总.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HTRU2鲁棒性审查与汇总</title><style>' + css + '</style><main>' + body + '</main></html>')
    for p, h in SEEN.items():
        check(sha(ROOT / p) == h, '本轮读取证据未变:' + p)
    dump('source_manifest.json', {'operation': 'read saved artifacts; verify arithmetic and metadata only', 'files': SEEN, 'frozen_files_verified': len(frozen)})
    dump('verification.json', {'status': 'PASS', 'mode': 'ANALYZED_saved_artifacts', 'checks': len(CHECKS), 'failed': [], 'methods': 19, 'attack_conditions': 361, 'baseline_references': 19, 'saved_vote_matrices': 20, 'new_embedding': 0, 'new_extraction': 0, 'new_attacks': 0, 'new_training': 0, 'statistical_interpretation_items_checked': 11, 'details': CHECKS})
    print(json.dumps({'output': rel(OUT), 'checks': len(CHECKS), 'mapping_drift': drift, 'cuixu': notes['cuixu']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
