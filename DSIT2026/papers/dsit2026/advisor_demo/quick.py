"""可独立运行的论文算例。固定已有experiment_inputs，直接调用原项目代码。"""
import sys
import numpy as np
from demo import classification, reconstruct, read, E, save_csv

def heatwave():
    import k4_mhw_domain_v1 as k4
    region='NE_Pacific'
    a=k4.inputs(region)
    j=0  # 固定输入文件的首列，不按检测结果挑格点。
    p=k4.OUT/'conditions'/region/'QIM-mhw-domain-v1/a0.01'
    m=k4.author()
    both=[]
    for series, saved in [(a['original'][:,j],k4.OUT/'baseline'/region),
                          (np.load(p/'sst.npy',mmap_mode='r')[:,j],p/'utility')]:
        ev,_=k4.detect_column(m,a['t'],series,a['tc'],a['climate'][:,j])
        mask=np.zeros(series.size,dtype=bool)
        for s,e in zip(ev['index_start'],ev['index_end']):
            mask[s:e+1]=True
        with np.load(saved/'arrays.npz') as z:
            np.testing.assert_array_equal(mask,z['membership'][:,j])
        both.append(mask[a['score']])
    save_csv('single_cell_daily_membership.csv',['日期','格点ID','原始热浪成员','水印热浪成员','是否改变'],zip(a['dates'][a['score']],np.repeat(a['grid'][j],both[0].size),both[0],both[1],both[0]!=both[1]))
    print(f'东北太平洋首格点 ID {a["grid"][j]}，现场运行两次 Hobday 检测（原始、水印各一次）。')
    print(f'2013–2020 年原始/水印热浪成员日 {both[0].sum()}/{both[1].sum()}，改变 {np.count_nonzero(both[0]!=both[1])}/{both[0].size} 格点日。')

if __name__=='__main__':
    case=sys.argv[1]
    if case in ('htru2','dry_bean'): classification(case)
    elif case=='sst':
        m=read(E/'tourism_ets_20261119/fixed_alpha_matrix.json')
        reconstruct(next(r['sst']['output_rmse'] for r in m if r['method']=='QIM'))
    elif case=='heatwave': heatwave()
    else: sys.exit('未知算例')
    print('PASS  与原实验对应记录一致')
