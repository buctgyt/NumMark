"""Restrict changes to slides 5–10; preserve slide data, layout and other pages."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree
import json

root = Path(__file__).resolve().parents[2]
src = root / 'ppt/已取得的阶段性成果/已取得的阶段性成果_方法与用途比较.pptx'
dst = src.with_name('已取得的阶段性成果_方法与用途比较_简化配色.pptx')
ns = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'}
colors = {'EAF4EF': 'FFFFFF', 'F9EDED': 'FFFFFF', 'F4F4F4': 'FFFFFF',
          '247052': '000000', 'AD4848': '000000', 'EDF3F8': 'F0F0F0',
          '586471': '595959'}
replacements = {
 '示例要求：50%更新后平均BER≤10%　　绿色：不超过10%；红色：超过10%；灰色：不支持。':
 '示例要求：50%更新后平均BER≤10%；末列列出筛选结果。',
 '绿色：本批完整恢复；红色：存在误码':
 '表内为平均BER（%）；保留方法见末列',
}
changed = []
with ZipFile(src) as zin, ZipFile(dst, 'w', ZIP_DEFLATED) as zout:
    for info in zin.infolist():
        data = zin.read(info.filename)
        if info.filename in {f'ppt/slides/slide{i}.xml' for i in range(5, 11)}:
            doc = etree.fromstring(data)
            for node in doc.xpath('//a:srgbClr', namespaces=ns):
                old = node.get('val')
                if old in colors:
                    node.set('val', colors[old])
            for node in doc.xpath('//a:t', namespaces=ns):
                if node.text in replacements:
                    node.text = replacements[node.text]
            data = etree.tostring(doc, xml_declaration=True, encoding='UTF-8', standalone=True)
            changed.append(info.filename)
        zout.writestr(info, data)

with ZipFile(src) as before, ZipFile(dst) as after:
    changed_parts = [n for n in before.namelist() if before.read(n) != after.read(n)]
    assert set(changed_parts) == set(changed)
    for filename in changed:
        a, b = [etree.fromstring(z.read(filename)) for z in (before, after)]
        old_text = a.xpath('//a:t/text()', namespaces=ns)
        new_text = b.xpath('//a:t/text()', namespaces=ns)
        assert [replacements.get(t, t) for t in old_text] == new_text
        # Text positions, shape extents and table dimensions are unchanged.
        for query in ['//a:xfrm', '//a:gridCol', '//a:tr/@h', '//a:rPr/@sz']:
            def values(doc):
                return [etree.tostring(n) if isinstance(n, etree._Element) else str(n)
                        for n in doc.xpath(query, namespaces=ns)]
            assert values(a) == values(b), (filename, query)
        assert not any(c in b.xpath('//a:srgbClr/@val', namespaces=ns)
                       for c in ['EAF4EF', 'F9EDED', '247052', 'AD4848', 'EDF3F8'])
report = {'output': str(dst), 'changed_slides': list(range(5, 11)),
          'other_package_parts_unchanged': True,
          'data_and_layout_unchanged': True,
          'style': 'Black text, white table body, gray headers and requirement panels; original blue section badge retained.'}
(root / 'reports/rp1_stage_results_ppt_monochrome/verification.json').write_text(
    json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
