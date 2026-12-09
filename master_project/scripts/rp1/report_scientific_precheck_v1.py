import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_scientific_precheck_v1'
def read(n):return json.loads((OUT/n).read_text())
e=read('eurosat_sample.json');eb=read('eurosat_baseline.json');p=read('pde_bounded_sample.json')
text=f"""# 第二科学领域：真实数据预检与接入候选

## Material Passport

- 日期：2026-10-22（Asia/Shanghai）；材料：真实数据预检。
- 范围：两类候选均保留；未执行水印实验，未选择正式数据集。
- 来源：EuroSAT作者仓库及Zenodo、PDEBench作者仓库及DaRUS。
- 小样本用于验证读取和评分流程；不能替代全量代表性实验。未登记用户已阅读。

## 实测对比

| 项目 | EuroSAT多光谱 | PDEBench二维不可压缩流 |
|---|---|---|
| 官方来源 | [作者仓库](https://github.com/phelber/EuroSAT)、[Zenodo](https://zenodo.org/records/7711810) | [作者仓库](https://github.com/pdebench/PDEBench)、[DaRUS数据](https://doi.org/10.18419/darus-2986) |
| 已读取真实数据 | 10类、每类6幅，共60幅GeoTIFF | 官方512网格文件中的1条轨迹、2个时间帧；速度与标量场为完整空间网格 |
| 结构与类型 | 64×64×13、uint16，保留13波段原始数值 | 速度完整源文件为4×1000×512×512×2、float32；标量场末维1；4为轨迹批次，1000为时间 |
| 数值检查 | 60幅全部有限，实测范围{eb['min_sample_value']:.0f}—{eb['max_sample_value']:.0f}，文件哈希无重复 | 读取样本全部有限；前两帧时间为{p['time_values']} |
| 空间／时间信息 | GeoTIFF含UTM CRS、像素尺度和位置；按CRS＋50km网格得到{eb['geographic_groups_50km']}个空间组 | HDF5自带生成配置：区域1×1、512×512、黏性0.01、DT=5e-5、每100步保存；速度边界ZERO |
| 预检任务 | 13个波段均值＋最近类别中心；训练折单独标准化；5折按空间组划分 | 一步帧持久性对照，正确使用时间轴；未训练神经网络 |
| 预检结果 | accuracy={eb['accuracy']:.4f}，macro-F1={eb['macro_f1']:.4f} | 速度下一帧持久性RMSE={p['next_frame_persistence_rmse']:.8g}，参考速度RMS={p['reference_velocity_rms']:.8g} |
| 数据规模 | 官方多光谱ZIP为{e['full_archive_bytes']/1e9:.3f}GB，本轮按ZIP分段取样 | 该文件{p['file_bytes']/1e9:.3f}GB、含4条轨迹；官方整个不可压缩流集合约2.3TB，正式研究可只取登记子集 |
| 许可证 | 作者仓库MIT，并提示Sentinel数据使用条款 | DaRUS CC BY 4.0 |

“像素值”目前只登记为文件中的数字量，不自动按10000缩放为物理反射率；13个通道的波段名称、顺序和物理指数定义还需绑定权威说明。PDE的时间步、边界和网格来自实际HDF5配置，不能把它当作周期边界场；是否使用中心差分、边界裁剪等诊断须另行登记。

## 接入前还要完成什么

| 候选 | 所需工程工作 | 所需正式评价协议 |
|---|---|---|
| EuroSAT | 多通道影像读写保护、多分类任务接口、固定特征或模型的原始基线 | 扩大有代表性的样本，按空间组和空间邻近条件划分；保护标签与地理信息；登记逐波段预算、相关性和分类结果 |
| PDEBench | 轨迹／时间／空间／变量轴适配、浮点精度与参数保护、固定推进模型 | 多个独立轨迹或种子划分；固定时间跨度；逐时间误差、物理诊断和边界处理；明确求解器输出为参考而非无误差真值 |

本轮EuroSAT精度仅说明60幅样本的分类流程可运行，不能与原论文全数据CNN精度比较。PDE的一步持久性误差仅为两个相邻时间帧的流程检查，不能声称已完成模型重建或长期预测基线。两者采样单位和任务不同，不按上述分数排序。

## 待用户选择

建议先接入EuroSAT：当前GeoTIFF结构、13通道、空间元数据和小型多分类流程已确认，适合先完成新增观测领域的评测接口。PDEBench保留为物理一致性与时间推进任务候选。如果论文希望优先突出物理机制，也可先接入PDEBench，并接受更高的数据和模型准备成本。

在用户选择前，两者保持并列候选；本报告不授权自动执行任一正式水印或模型训练协议。

## 可复核材料

- [EuroSAT样本结构与哈希](eurosat_sample.json)、[空间组基线](eurosat_baseline.json)。
- [PDE有界样本与实际生成配置](pde_bounded_sample.json)；原始数据数组在data/raw/pdebench_precheck/sample_bounded.npz。
- 分段获取记录保存Content-Range、分段哈希与每幅TIFF的ZIP CRC校验；未下载全文件，未声称校验完整ZIP或HDF5的官方MD5。
- 科学数据读取依赖隔离在artifacts/scientific_precheck_deps，未改写旧实验环境。
"""
(OUT/'report.md').write_text(text)
dump(OUT/'decision.json',dict(status='awaiting_user_priority',recommended='D06_EuroSAT_multispectral',
 alternatives=['D06_EuroSAT_multispectral','D07_PDEBench_NS_incompressible'],both_real_samples_read=True,
 formal_dataset_adapters_ready=False,report_sha256=sha256(OUT/'report.md')))
print('Scientific candidate report prepared.')
