"""Render Figure 1 with protection and utility result exits; no changes to prose or experiments."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath

PAPER = Path(__file__).resolve().parent
OUT = PAPER / 'figures'
protected = [PAPER / n for n in (
    'manuscript_content.json', 'manuscript_en.tex', 'manuscript_zh.tex',
    'manuscript_en.pdf', 'manuscript_zh.pdf')]
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
before = {str(p): digest(p) for p in protected}
for font_file in sorted((PAPER / 'fonts/carlito').glob('*.ttf')):
    font_manager.fontManager.addfont(str(font_file))
plt.rcParams.update({'font.family': 'Carlito', 'font.size': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
# WAVES Figure 1 flat-fill RGB values, sampled from the published PDF.
# Its figure text is rasterized; Carlito matches the sans-serif style,
# without asserting that the original font family has been identified.
GRAY = BLUE = WARM = '#000000'
PALETTE = {'peach':'#FBE5D6', 'blue':'#DEEBF7',
           'green':'#E2F0D9', 'yellow':'#FFF2CC'}
fig = plt.figure(figsize=(8.7, 3.0), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 626.4), ylim=(0, 216)); ax.axis('off')
texts = []
paths = []

def text(x, y, s, bold=False, color=GRAY, ha='center'):
    t = ax.text(x, y, s, ha=ha, va='center', fontsize=9 if bold else 8,
                weight='bold' if bold else 'normal', color=color,
                linespacing=1.3, zorder=5)
    texts.append(t)
    return t

def box(x, y, w, h, fill='white', edge='none', radius=4):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                       facecolor=fill, edgecolor=edge, linewidth=.85, zorder=1)
    ax.add_patch(p)
    return p

def line(points, color=GRAY, arrow=True):
    assert all(a[0] == b[0] or a[1] == b[1] for a, b in zip(points, points[1:])), points
    paths.append(points)
    path = MPath(points, [MPath.MOVETO] + [MPath.LINETO] * (len(points)-1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle='-|>' if arrow else '-',
                                mutation_scale=7, color=color, linewidth=1.0, zorder=3))

def data_icon(x, y, watermarked=False, width=47.43, height=33.66):
    pad, gap = 2, 1.5
    cell_w = (width - 2*pad - 3*gap) / 4
    cell_h = (height - 2*pad - 2*gap) / 3
    for i in range(4):
        for j in range(3):
            c = '#9DC3E6' if watermarked and (i+j)%3==0 else '#E7E6E6'
            ax.add_patch(Rectangle((x+pad+i*(cell_w+gap),y+pad+j*(cell_h+gap)),
                                   cell_w,cell_h,facecolor=c,edgecolor='none'))
    ax.add_patch(Rectangle((x,y),width,height,facecolor='none',edgecolor=GRAY,lw=.7))

# A horizontal preparation sequence precedes the two evaluation lanes.
data_icon(25.56, 103.67)
text(49.275, 89.9, 'Original\ndata', True).set_fontsize(7.2)
line([(72.99,120.5),(79.875,120.5)])
box(79.875, 109.025, 38.25, 22.95, PALETTE['blue'], GRAY)
text(99, 125.09, 'Watermark', True).set_fontsize(7.2)
text(99, 115.91, 'Embedding', True).set_fontsize(7.2)
line([(118.125,120.5),(125.01,120.5)])
data_icon(125.01, 103.67, True)
text(148.725, 89.9, 'Watermarked\ndata', True).set_fontsize(7.2)

# Two independent branches from the saved carrier.
line([(172.44, 120.5), (200, 120.5)], GRAY, False)
line([(200, 120.5), (200, 172), (224, 172)], WARM)
line([(200, 120.5), (200, 69), (224, 69)], BLUE)
ax.plot(200, 120.5, 'o', ms=2.7, color=GRAY, zorder=4)

# Protection lane: three steps, no nested implementation details.
box(213, 146, 300, 64, PALETTE['peach'], GRAY)
text(224, 198, 'Protection evaluation', True, WARM, 'left')
box(224, 158, 66, 28, 'white', GRAY)
text(257, 172, 'Attacks', True, WARM).set_fontsize(8)
line([(290,172), (318,172)], WARM)
box(318, 158, 66, 28, 'white', GRAY)
text(351, 172, 'Extraction', True, WARM).set_fontsize(8)
line([(384,172), (412,172)], WARM)
box(412, 158, 88, 28, PALETTE['green'], GRAY)
text(456, 172, 'BER / mBER', True, WARM).set_fontsize(8)

# Utility lane: serial admission, then three short scenario paths.
box(213, 6, 300, 132, PALETTE['blue'], GRAY)
text(224, 126, 'Utility evaluation', True, BLUE, 'left')
box(224, 50, 40, 38, PALETTE['yellow'], GRAY)
text(244, 69, 'Clean gate', True, BLUE).set_fontsize(8)
line([(264,69),(270,69)], BLUE, False)
line([(270,35),(270,103)], BLUE, False)

for y, title in [
    (103, 'Model Input'),
    (69, 'Training Input'),
    (35, 'Fixed-domain computation'),
]:
    line([(270,y),(280,y)], BLUE)
    box(280,y-14,100,28,'white',GRAY)
    text(330,y,title,True,BLUE).set_fontsize(8)

# Only S1/S2 connect to task performance. S3 has its own preservation arrow.
line([(380,103),(389,103),(389,69),(380,69)],BLUE,False)
line([(389,86),(414,86)],BLUE)
# A downward arrow shows that the shared model outputs also enter preservation.
# The domain-computation route remains horizontal and never points upward.
line([(402,86),(402,35)],BLUE)
line([(380,35),(414,35)],BLUE)
ax.plot(402,86,'o',ms=2.2,color=BLUE,zorder=4)

box(414, 65, 86, 42, PALETTE['green'], GRAY)
text(457, 86, 'Task performance', True, BLUE).set_fontsize(8)
box(414, 14, 86, 42, PALETTE['green'], GRAY)
text(457, 35, 'Output preservation', True, BLUE).set_fontsize(8)

# Explicit outputs of the two evaluation branches.
line([(513,172),(546,172)], WARM)
box(546,151,74,42,PALETTE['green'],GRAY)
text(583,172,'Protection\nresults',True).set_fontsize(9)
line([(513,72),(546,72)], BLUE)
box(546,51,74,42,PALETTE['green'],GRAY)
text(583,72,'Utility\nresults',True).set_fontsize(9)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
frame = fig.bbox
overflow = [t.get_text() for t in texts if not frame.contains(*t.get_window_extent(renderer).p0)
            or not frame.contains(*t.get_window_extent(renderer).p1)]
assert not overflow, overflow
for t in texts:
    if t.get_text() in ('Protection\nresults','Utility\nresults'):
        bounds = t.get_window_extent(renderer).transformed(ax.transData.inverted())
        center_y = 172 if t.get_text().startswith('Protection') else 72
        assert 550 <= bounds.x0 and bounds.x1 <= 616
        assert center_y - 17 <= bounds.y0 and bounds.y1 <= center_y + 17
removed = ('vs. original message', 'vs. fixed targets', 'Change from baseline',
           'Pass only', 'saved carrier', 'vs. original outputs', '· unattacked',
           'Fixed model', 'Retrain → clean evaluation', 'Fixed rules')
assert not any(s in t.get_text() for s in removed for t in texts)
assert not any(t.get_text() in ('S1','S2','S3') for t in texts)
assert 172-120.5 == 120.5-69
module_titles = ('Model Input','Training Input','Fixed-domain computation')
assert {t.get_fontsize() for t in texts if t.get_text() in module_titles} == {8}
for ext in ('png','pdf','svg'):
    fig.savefig(OUT / f'benchmark_framework.{ext}', dpi=300, facecolor='white')
assert before == {str(p): digest(p) for p in protected}, 'Manuscript changed'
(PAPER/'checks/benchmark_rewrite/framework_layout.json').write_text(json.dumps({
    'status':'PASS', 'outside_text':overflow, 'new_experiments':0,
    'final_outputs':['Protection results','Utility results'],
    'result_module_size_pt':[74,42], 'result_modules_aligned':True,
    'result_exit_arrows':[[[513,172],[546,172]],[[513,72],[546,72]]],
    'manuscript_unchanged': True, 'protected_sha256': before,
    'style_reference':'https://arxiv.org/pdf/2401.08573 (Figure 1 and Figure 2)',
    'palette':PALETTE, 'font_family':'Carlito',
    'font_match':'Similar sans-serif style; source figure font not identified',
    'size_inches':[8.7,3.0], 'font_sizes_pt':[7.2,8,9], 'text_overflow':overflow,
    'removed_labels': list(removed), 'all_connectors_orthogonal': True,
    'alignment': {'protection_y':172, 'utility_scenario_y':[103,69,35],
                  'gate_center_y':69, 'performance_center_y':86,
                  'carrier_branch_center_y':120.5, 'branch_vertical_lengths':[51.5,51.5],
                  'preservation_center_y':35, 'preservation_entry_y':[35],
                  'preparation_flow':'Original data → Watermark Embedding → Watermarked data',
                  'preparation_scale_factor':0.765,
                  'latest_preparation_scale_factor':0.9,
                  'data_module_size_pt':[47.43,33.66],
                  'embedding_module_size_pt':[38.25,22.95],
                  'preparation_arrow_lengths':[6.885,6.885],
                  'protection_arrow_lengths':[28,28],
                  'result_box_right_margin_pt':13,
                  'protection_module_size_pt':[66,28]},
    'routing':{'carrier':['attacks','clean_gate'],
               'clean_gate':['S1','S2','S3'],
               'S1':['task_performance','output_preservation'],
               'S2':['task_performance','output_preservation'],
               'S3':['output_preservation'],
               'protection_evaluation':['protection_results'],
               'utility_evaluation':['utility_results']}
}, indent=2)+'\n')
print(OUT / 'benchmark_framework.png')
