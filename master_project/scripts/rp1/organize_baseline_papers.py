"""Centralize reviewed PDF sources while keeping frozen legacy paths readable."""
from pathlib import Path
import hashlib
import json
import os
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'baselines_paper'
RENAMES = {
    'SISD_IPSN_2010.pdf': 'Self-Identifying Sensor Data.pdf',
    'Shehab_CERIAS_2006_41.pdf': 'Watermarking Relational Databases Using Optimization Based Techniques.pdf',
    'C01.pdf': 'Self-Identifying Data for Fair Use.pdf',
    'C03.pdf': 'Resilient Rights Protection for Sensor Streams.pdf',
    'C06.pdf': 'Embedding and Retrieving Private Metadata in Electrocardiograms.pdf',
    'dct2018.pdf': 'A fragile zero watermarking schema to check integrity of relational databases based on discrete cosines transform.pdf',
    'li2003vpk.pdf': 'Constructing a Virtual Primary Key for Fingerprinting Relational Data.pdf',
    'gort_thesis.pdf': 'A High Capacity and Robust Image-Based Watermarking Technique for Relational Data - thesis.pdf',
    'cui2020.pdf': 'Research on Copyright Protection Method of Material Genome Engineering Data Based on Zero-Watermarking.pdf',
    'RCV_JUSTC-2023-0091.pdf': 'A statistical characteristics preserving watermarking scheme for time series databases.pdf',
    'dwt.pdf': 'Dataset Watermarking Using the Discrete Wavelet Transform - repository version.pdf',
    'dwt_publisher.pdf': 'Dataset Watermarking Using the Discrete Wavelet Transform - publisher version.pdf',
    'energy.pdf': 'Deep-Learning-based Frequency-Domain Watermarking for Energy System Time Series Data Asset Protection.pdf',
    'sion.pdf': 'Rights Protection for Relational Data.pdf',
    'medical_cp.pdf': 'An Optimized Information-Preserving Relational Database Watermarking Scheme for Ownership Protection of Medical Data.pdf',
    'ontology.pdf': 'Robust Watermarking of Relational Databases with Ontology-Guided Distortion Control.pdf',
    'physics.pdf': 'historical_out_of_scope/Embedding Trust at Scale - Physics-Aware Neural Watermarking.pdf',
    'G02.pdf': 'historical_out_of_scope/TabWak - A Watermark for Tabular Diffusion Models.pdf',
    'N06_author_thesis_lead.pdf': 'reference_materials/N06_author_CV_not_a_thesis.pdf',
    'S07_pdf.pdf': '基于DCT域数字水印技术的DEM版权保护研究.pdf',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan = json.loads((OUT/'_catalog_plan.json').read_text())
    rows = []; seen = {}
    for item in sorted(plan, key=lambda r:not r['path'].startswith('baselines_paper/')):
        old = ROOT/item['path']; digest = sha(old)
        dest = OUT/RENAMES.get(old.name, old.name)
        if old.parent == OUT: dest = old
        if digest in seen: dest = seen[digest]
        if dest.exists(): assert sha(dest) == digest, ('name collision',dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        row = dict(original_path=item['path'], canonical_path=str(dest.relative_to(ROOT)),
            sha256=digest, pages=item['pages'], bytes=old.stat().st_size,
            source_type=('author_CV_not_paper' if 'reference_materials' in dest.parts else 'research_publication'),
            benchmark_scope=('historical_excluded' if 'historical_out_of_scope' in dest.parts else 'literature_archive_not_automatic_baseline_registration'),
            legacy_path_policy='relative_symlink; same original bytes')
        rows.append(row)
        # Save recoverable destination plan before each rename.
        (OUT/'catalog.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        if old != dest:
            if not dest.exists(): old.rename(dest)
            elif not old.is_symlink(): old.unlink()  # Verified byte-identical canonical copy already exists.
            if not old.is_symlink(): old.symlink_to(os.path.relpath(dest,old.parent))
        assert old.exists() and sha(old) == digest and sha(dest) == digest
        seen[digest] = dest
    lines = ['# 项目论文集中目录', '',
        '原论文PDF统一存放于本目录；文件名简写已展开。同一论文的不同版本按不同文件保留，只按SHA256合并字节完全一致的副本。旧路径保留相对符号链接，冻结协议的文件哈希不变。', '',
        '本目录是文献存档，不等于正式baseline清单。已退出范围的Physics-aware和TabWak放在historical_out_of_scope；历史误下载的作者履历单列reference_materials，不冒充论文。实验图、组会预览PDF、软件图标和提取文本仍留在原用途目录。', '',
        f'本次登记{len(rows)}个原路径、{len(seen)}份不同PDF；其中{sum(r["source_type"]=="research_publication" for r in rows)}个出版物路径及1份作者履历。', '',
        '[迁移与哈希索引](catalog.json)', '', '| 文件 | 页数 | 旧位置 |', '|---|---:|---|']
    for r in rows:
        p = Path(r['canonical_path']).relative_to('baselines_paper')
        lines.append(f'| [{p.name}]({quote(str(p))}) | {r["pages"]} | `{r["original_path"]}` |')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print('ARCHIVE_VERIFIED',len(rows),'paths;',len(seen),'distinct PDFs')


if __name__ == '__main__': main()
