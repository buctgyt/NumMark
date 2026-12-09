"""Compact, standalone Figure 1 preview. Does not update manuscript assets."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath

OUT = Path(__file__).resolve().parent
PAPER = OUT.parents[1]
protected = [PAPER / n for n in (
    'manuscript_content.json', 'manuscript_en.tex', 'manuscript_zh.tex',
    'manuscript_en.pdf', 'manuscript_zh.pdf', 'plot_framework_terms.py',
    'figures/benchmark_framework.pdf', 'figures/benchmark_framework.png')]
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
before = {str(p): digest(p) for p in protected}
for font_file in sorted((OUT / 'fonts').glob('*.ttf')):
    font_manager.fontManager.addfont(str(font_file))
plt.rcParams.update({'font.family': 'Carlito', 'font.size': 8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
# WAVES Figure 1 flat-fill RGB values, sampled from the published PDF.
# Its figure text is rasterized; Carlito matches the sans-serif style,
# without asserting that the original font family has been identified.
GRAY = BLUE = WARM = '#000000'
PALETTE = {'peach':'#FBE5D6', 'blue':'#DEEBF7',
           'green':'#E2F0D9', 'yellow':'#FFF2CC'}
fig = plt.figure(figsize=(7.2, 3.0), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 518.4), ylim=(0, 216)); ax.axis('off')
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

def data_icon(x, y, watermarked=False):
    for i in range(4):
        for j in range(3):
            c = '#9DC3E6' if watermarked and (i+j)%3==0 else '#E7E6E6'
            ax.add_patch(Rectangle((x+i*7,y+j*5),6,4,facecolor=c,edgecolor='none'))
    ax.add_patch(Rectangle((x-1,y-1),29,16,facecolor='none',edgecolor=GRAY,lw=.7))

# Data preparation stays outside the two evaluation lanes.
data_icon(33, 199)
text(47, 189, 'Original data', True)
line([(47, 179), (47, 167)])
box(5, 137, 84, 30, PALETTE['blue'], GRAY)
text(47, 158, 'Watermark', True)
text(47, 146, 'adapter', True)
line([(47, 137), (47, 130.5)])
data_icon(33, 113.5, True)
text(47, 95.5, 'Watermarked\ndata', True)

# Two independent branches from the saved carrier.
line([(75, 120.5), (101, 120.5)], GRAY, False)
line([(101, 120.5), (101, 172), (123, 172)], WARM)
line([(101, 120.5), (101, 69), (123, 69)], BLUE)
ax.plot(101, 120.5, 'o', ms=2.7, color=GRAY, zorder=4)

# Protection lane: three steps, no nested implementation details.
box(113, 146, 400, 64, PALETTE['peach'], GRAY)
text(124, 198, 'Protection evaluation', True, WARM, 'left')
box(123, 158, 90, 28, 'white', GRAY)
text(168, 172, 'Attacks', True, WARM).set_fontsize(8)
line([(213,172), (253,172)], WARM)
box(253, 158, 90, 28, 'white', GRAY)
text(298, 172, 'Extraction', True, WARM).set_fontsize(8)
line([(343,172), (383,172)], WARM)
text(442, 172, 'BER / mBER', True, WARM)

# Utility lane: serial admission, then three short scenario paths.
box(113, 6, 400, 132, PALETTE['blue'], GRAY)
text(124, 126, 'Utility evaluation', True, BLUE, 'left')
box(123, 50, 57, 38, PALETTE['yellow'], GRAY)
text(151.5, 69, 'Clean gate', True, BLUE).set_fontsize(8)
line([(180,69),(190,69)], BLUE, False)
line([(190,35),(190,103)], BLUE, False)

for y, tag, title, desc in [
    (103, 'S1', 'Model Input', 'Fixed model'),
    (69, 'S2', 'Training Input', 'Retrain → clean evaluation'),
    (35, 'S3', 'Fixed-domain computation', 'Fixed rules'),
]:
    line([(190,y),(200,y)], BLUE)
    box(200,y-14,140,28,'white',GRAY)
    text(270,y+6,title,True,BLUE).set_fontsize(8)
    text(270,y-6,desc)

# Only S1/S2 connect to task performance. S3 has its own preservation arrow.
line([(340,103),(351,103),(351,69),(340,69)],BLUE,False)
line([(351,86),(384,86)],BLUE)
# A downward arrow shows that the shared model outputs also enter preservation.
# The domain-computation route remains horizontal and never points upward.
line([(369,86),(369,35)],BLUE)
line([(340,35),(384,35)],BLUE)
ax.plot(369,86,'o',ms=2.2,color=BLUE,zorder=4)

box(384, 65, 116, 42, PALETTE['green'], GRAY)
text(442, 86, 'Task performance', True, BLUE).set_fontsize(8)
box(384, 14, 116, 42, PALETTE['green'], GRAY)
text(442, 35, 'Output preservation', True, BLUE).set_fontsize(8)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
frame = fig.bbox
overflow = [t.get_text() for t in texts if not frame.contains(*t.get_window_extent(renderer).p0)
            or not frame.contains(*t.get_window_extent(renderer).p1)]
assert not overflow, overflow
removed = ('vs. original message', 'vs. fixed targets', 'Change from baseline',
           'Pass only', 'saved carrier', 'vs. original outputs', '· unattacked')
assert not any(s in t.get_text() for s in removed for t in texts)
assert not any(t.get_text() in ('S1','S2','S3') for t in texts)
assert 172-120.5 == 120.5-69
module_titles = ('Model Input','Training Input','Fixed-domain computation')
assert {t.get_fontsize() for t in texts if t.get_text() in module_titles} == {8}
for ext in ('png','pdf','svg'):
    fig.savefig(OUT / f'figure1_dataflow_preview.{ext}', dpi=300, facecolor='white')
assert before == {str(p): digest(p) for p in protected}, 'Manuscript changed'
(OUT/'verification.json').write_text(json.dumps({
    'manuscript_unchanged': True, 'protected_sha256': before,
    'style_reference':'https://arxiv.org/pdf/2401.08573 (Figure 1 and Figure 2)',
    'palette':PALETTE, 'font_family':'Carlito',
    'font_match':'Similar sans-serif style; source figure font not identified',
    'size_inches':[7.2,3.0], 'font_sizes_pt':[8,9], 'text_overflow':overflow,
    'removed_labels': list(removed), 'all_connectors_orthogonal': True,
    'alignment': {'protection_y':172, 'utility_scenario_y':[103,69,35],
                  'gate_center_y':69, 'performance_center_y':86,
                  'carrier_branch_center_y':120.5, 'branch_vertical_lengths':[51.5,51.5],
                  'preservation_center_y':35, 'preservation_entry_y':[35],
                  'protection_arrow_lengths':[40,40],
                  'result_box_right_margin_pt':13,
                  'protection_module_size_pt':[90,28]},
    'routing':{'carrier':['attacks','clean_gate'],
               'clean_gate':['S1','S2','S3'],
               'S1':['task_performance','output_preservation'],
               'S2':['task_performance','output_preservation'],
               'S3':['output_preservation']}
}, indent=2)+'\n')
print(OUT / 'figure1_dataflow_preview.png')
