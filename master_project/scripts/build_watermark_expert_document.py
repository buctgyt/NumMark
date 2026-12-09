"""Build a self-contained, printable HTML discussion document using stdlib only."""
from pathlib import Path
import html
import re
import os
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
STEM = 'watermark_expert_review_zh'


def build_svg():
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 1150" role="img" aria-labelledby="title desc">
<title id="title">水印嵌入、科学验收与盲检测流程</title>
<desc id="desc">先确定用途与科学界值，再由原始训练数据生成小幅反向周对水印。科学验收与盲检测均通过才形成分发版本；失败则调整并重新验证。橙色节点为拟增加的专家约束。</desc>
<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="none" stroke="#65778a" stroke-width="1.4"/></marker></defs>
<rect width="1160" height="1150" rx="18" fill="#f5f8fb"/>
<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;fill:#21354b}.heading{font-size:23px;font-weight:700}.line{font-size:19px}.small{font-size:17px;fill:#50647a}.arrow{stroke:#65778a;stroke-width:2;fill:none;marker-end:url(#arrow)}</style>
<text x="580" y="42" text-anchor="middle" class="heading">科学用途决定约束，科学验收与检测能力共同决定是否通过</text>''']

    def box(x, y, w, h, title, lines, proposed=False):
        fill, stroke = ('#fff1dc', '#ce8d34') if proposed else ('#ffffff', '#7398b7')
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<text x="{x+w/2}" y="{y+34}" text-anchor="middle" class="heading">{html.escape(title)}</text>')
        for i, line in enumerate(lines):
            parts.append(f'<text x="{x+w/2}" y="{y+64+27*i}" text-anchor="middle" class="line">{html.escape(line)}</text>')

    def arrow(d):
        parts.append(f'<path d="{d}" class="arrow"/>')

    box(70, 75, 1020, 105, '① 专家确定用途、保护对象与容许变化【拟增加完整约束】', ['明确区域、趋势、事件和下游任务；冻结界值与必须支持的加工方式'], True)
    box(70, 235, 475, 115, '② 原始数据与数据检查【已有】', ['周尺度 SST + 官方海陆掩膜', '保留原始文件；划分 Train / Test'])
    box(615, 235, 475, 115, '③ 编码与密钥图案【已有】', ['64 位标识 + CRC → 重复编码 240 位', '密钥生成空间分组和正负符号'])
    arrow('M307 180 V235')
    arrow('M852 180 V235')
    box(70, 405, 475, 115, '④ 计算允许幅度', ['已有：min(0.001 × σ_train, 0.01°C)', '拟增加：保护区、阈值和区域约束'], True)
    arrow('M307 350 V405')
    box(70, 575, 475, 115, '⑤ 生成候选水印副本【已有】', ['同一格点：第 1 周 +d，第 2 周 −d', '写入 float32；测试集保持原样'])
    arrow('M307 520 V575')
    arrow('M852 350 V552 H470 V575')
    box(615, 575, 475, 115, '⑥ 盲检测【已有】', ['候选数据 + 密钥 + 配置 + 官方掩膜', '周对差分 → 累计相关 → 解码 / CRC'])
    arrow('M545 632 H615')
    box(70, 745, 475, 115, '⑦ 科学影响验收', ['已有：部分统计与 S-DEIM 实验', '待补：面积权重、趋势、事件等'], True)
    box(615, 745, 475, 115, '⑧ 检测性能验收', ['已有：完整数据与少量负对照', '待补：误报校准、量化与裁剪等'], True)
    arrow('M307 690 V745')
    arrow('M852 690 V745')
    box(300, 915, 560, 82, '⑨ 两类验收都满足预先要求？', ['任一失败：调整设计，并重新进行两类验证'], True)
    arrow('M307 860 V886 H465 V915')
    arrow('M852 860 V886 H700 V915')
    parts.append('<path d="M300 956 H30 V463 H70" class="arrow" stroke-dasharray="7 5"/>')
    box(300, 1045, 560, 75, '⑩ 形成限定用途的分发版本', ['记录参数、适用范围、验证结果与文件哈希'])
    arrow('M580 997 V1045')
    parts.append('<text x="602" y="1026" class="small">通过</text>')
    parts.append('</svg>')
    result = '\n'.join(parts)
    ET.fromstring(result)
    return result


def inline(text):
    tokens = []

    def save(fragment):
        tokens.append(fragment)
        return f'\x00{len(tokens)-1}\x00'

    text = re.sub(r'`([^`]+)`', lambda m: save('<code>'+html.escape(m[1])+'</code>'), text)

    def link(m):
        label, target = m[1], m[2]
        if target.startswith(str(ROOT)):
            target = os.path.relpath(target, REPORTS)
        return save(f'<a href="{html.escape(target, quote=True)}">{html.escape(label)}</a>')

    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, text)
    text = html.escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    return re.sub(r'\x00(\d+)\x00', lambda m: tokens[int(m[1])], text)


def render(markdown, svg):
    lines = markdown.splitlines()
    out, toc = [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith('```'):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith('```'):
                block.append(lines[i])
                i += 1
            out.append('<pre><code>'+html.escape('\n'.join(block))+'</code></pre>')
            i += 1
        elif line.startswith('!['):
            out.append('<figure>'+svg+'<figcaption>橙色节点包含拟增加或待专家确认的要求；蓝色节点为当前实现主流程。</figcaption></figure>')
            i += 1
        elif line.startswith('#'):
            match = re.match(r'(#{1,6}) (.*)', line)
            level, title = len(match[1]), match[2]
            anchor = f'section-{len(out)}'
            out.append(f'<h{level} id="{anchor}">{inline(title)}</h{level}>')
            if level == 2:
                toc.append(f'<a href="#{anchor}">{html.escape(title)}</a>')
            i += 1
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                row = [cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', cell) for cell in row):
                    rows.append(row)
                i += 1
            table = '<div class="table-wrap"><table><thead><tr>'
            table += ''.join('<th>'+inline(c)+'</th>' for c in rows[0])+'</tr></thead><tbody>'
            for row in rows[1:]:
                table += '<tr>'+''.join('<td>'+inline(c)+'</td>' for c in row)+'</tr>'
            out.append(table+'</tbody></table></div>')
        elif re.match(r'^(- |\d+\. )', line):
            ordered = bool(re.match(r'^\d+\. ', line))
            tag = 'ol' if ordered else 'ul'
            entries = []
            while i < len(lines) and re.match(r'^(- |\d+\. )', lines[i]):
                entries.append('<li>'+inline(re.sub(r'^(- |\d+\. )', '', lines[i]))+'</li>')
                i += 1
            out.append(f'<{tag}>'+''.join(entries)+f'</{tag}>')
        elif line.startswith('> '):
            out.append('<blockquote>'+inline(line[2:])+'</blockquote>')
            i += 1
        else:
            paragraph = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r'^(#|\||```|!\[|> |\d+\. |- )', lines[i]):
                paragraph.append(lines[i])
                i += 1
            out.append('<p>'+inline(' '.join(paragraph))+'</p>')
    return '\n'.join(out), ''.join(toc)


def main():
    svg = build_svg()
    (REPORTS / 'watermark_expert_review_flow.svg').write_text(svg, encoding='utf-8')
    body, toc = render((REPORTS / (STEM+'.md')).read_text(encoding='utf-8'), svg)
    document = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OISST 水印方案与科学约束｜专家讨论稿</title>
<style>
:root{color-scheme:light;--ink:#203348;--muted:#596c7d;--line:#d8e2eb;--accent:#195f85}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf2f6;color:var(--ink);font:16px/1.85 system-ui,"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif}
main{max-width:1080px;margin:36px auto;padding:48px 60px 64px;background:#fff;border-top:7px solid var(--accent);box-shadow:0 10px 35px #1c3c5510}
h1{font-size:32px;line-height:1.45;letter-spacing:.02em;margin:0 0 20px}h2{font-size:25px;margin:46px 0 16px;padding-top:14px;border-top:1px solid var(--line);line-height:1.5}h3{font-size:20px;margin:26px 0 10px;line-height:1.6}
p{margin:12px 0}a{color:var(--accent);text-underline-offset:3px}strong{font-weight:700;color:#173c59}nav{max-width:1080px;margin:24px auto -18px;padding:20px 30px;background:#e1ebf2;border-radius:8px}nav strong{display:block;margin-bottom:9px}nav a{display:inline-block;margin:3px 18px 3px 0;font-size:14px;text-decoration:none}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.7;margin:16px 0}th,td{border:1px solid var(--line);padding:10px 12px;text-align:left;vertical-align:top}th{background:#eaf1f7;font-weight:700}tbody tr:nth-child(even){background:#f8fafc}.table-wrap{overflow-x:auto}
code{font:0.91em/1.7 ui-monospace,"Cascadia Code",Consolas,monospace;background:#f0f4f7;padding:2px 4px;border-radius:3px;overflow-wrap:anywhere}pre{padding:18px 22px;background:#eff4f8;border-left:3px solid #7398b7;white-space:pre-wrap;overflow-wrap:anywhere}pre code{background:none;padding:0}blockquote{margin:20px 0;padding:16px 22px;background:#fff4e5;border-left:4px solid #ce8d34}
li{margin:8px 0}figure{margin:25px 0}figure svg{width:100%;height:auto;display:block}figcaption{font-size:13px;color:var(--muted);text-align:center;margin-top:10px}.note{font-size:13px;color:var(--muted)}
@media(max-width:700px){main{padding:25px 18px;margin:15px 0}h1{font-size:26px}h2{font-size:22px}nav{margin:12px 10px}table{min-width:560px}body{font-size:15px}}
@media print{@page{size:A4;margin:16mm 14mm}body{background:#fff;font-size:10pt;line-height:1.65}main{margin:0;padding:0;border:0;box-shadow:none;max-width:none}nav{display:none}h1{font-size:23pt}h2{font-size:16pt;margin-top:22pt}h3{font-size:12pt}h1,h2,h3{break-after:avoid}table{font-size:8.3pt;line-height:1.55}th,td{padding:5pt 6pt}tr{break-inside:avoid}thead{display:table-header-group}.table-wrap{overflow:visible}figure{break-inside:avoid;margin:12pt 0}figure svg{max-height:220mm}pre,blockquote{break-inside:avoid}a{color:inherit;text-decoration:none}p{orphans:3;widows:3}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
</style></head><body><nav aria-label="文档目录"><strong>阅读目录</strong>''' + toc + '''</nav><main>''' + body + '''<hr><p class="note">本 HTML 内嵌流程图，可离线阅读，并通过浏览器打印为 PDF。文中的本地依据链接需要保留对应项目文件。</p></main></body></html>'''
    destination = REPORTS / (STEM+'.html')
    destination.write_text(document, encoding='utf-8')
    print(f'Wrote {destination} ({destination.stat().st_size:,} bytes)')
    print(f'Wrote {REPORTS / "watermark_expert_review_flow.svg"}')


if __name__ == '__main__':
    main()
