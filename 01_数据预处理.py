"""
古代玻璃制品的成分分析与鉴别 — 数据预处理
=============================================
功能：读取附件数据、合并表单、成分有效性验证、缺失值处理
"""

import pandas as pd
import numpy as np

# ========== 1. 读取原始数据 ==========
f1 = pd.read_excel('/Users/mac/Desktop/2题/附件.xlsx', sheet_name='表单1')
f2 = pd.read_excel('/Users/mac/Desktop/2题/附件.xlsx', sheet_name='表单2')
f3 = pd.read_excel('/Users/mac/Desktop/2题/附件.xlsx', sheet_name='表单3')

化学成分列 = [
    '二氧化硅(SiO2)', '氧化钠(Na2O)', '氧化钾(K2O)', '氧化钙(CaO)',
    '氧化镁(MgO)', '氧化铝(Al2O3)', '氧化铁(Fe2O3)', '氧化铜(CuO)',
    '氧化铅(PbO)', '氧化钡(BaO)', '五氧化二磷(P2O5)', '氧化锶(SrO)',
    '氧化锡(SnO2)', '二氧化硫(SO2)'
]

print("=" * 60)
print("表单1 — 基本信息")
print(f"样本量: {len(f1)}")
print(f"类型分布:\n{f1['类型'].value_counts()}")
print(f"风化分布:\n{f1['表面风化'].value_counts()}")

print("\n" + "=" * 60)
print("表单2 — 已分类成分数据")
print(f"样本量: {len(f2)}")

# ========== 2. 将表单2的采样点与表单1的信息关联 ==========
import re


def 解析采样点编号(sid):
    """从采样点名称中提取文物编号"""
    sid_str = str(sid)
    nums = re.findall(r'\d+', sid_str)
    return int(nums[0]) if nums else None


f2['文物编号'] = f2['文物采样点'].apply(解析采样点编号)
# 合并表单1的信息
f2 = f2.merge(f1[['文物编号', '纹饰', '类型', '颜色', '表面风化']], on='文物编号', how='left')

print(f"\n关联后样本量: {len(f2)}")
print(f"类型分布:\n{f2['类型'].value_counts()}")
print(f"风化分布:\n{f2['表面风化'].value_counts()}")

# ========== 3. 成分有效性验证（85%~105%） ==========
f2['成分总和'] = f2[化学成分列].fillna(0).sum(axis=1)
f2['数据有效'] = (f2['成分总和'] >= 85) & (f2['成分总和'] <= 105)

print(f"\n成分总和统计:")
print(f"  最小值: {f2['成分总和'].min():.2f}%")
print(f"  最大值: {f2['成分总和'].max():.2f}%")
print(f"  平均值: {f2['成分总和'].mean():.2f}%")
print(f"  有效样本: {f2['数据有效'].sum()}/{len(f2)}")

# 标记无效数据
无效 = f2[~f2['数据有效']]
if len(无效) > 0:
    print(f"\n⚠ 无效数据（总和不在85%-105%之间）:")
    for _, row in 无效.iterrows():
        print(f"  {row['文物采样点']}: 总和={row['成分总和']:.2f}%")

# ========== 4. 缺失值统计 ==========
缺失统计 = f2[化学成分列].isna().sum()
缺失率 = 缺失统计 / len(f2) * 100
缺失汇总 = pd.DataFrame({'缺失数量': 缺失统计, '缺失率(%)': 缺失率.round(1)})
print(f"\n各成分缺失情况:\n{缺失汇总[缺失汇总['缺失数量'] > 0]}")

# ========== 5. 保存预处理后的数据 ==========
f2.to_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f2.pkl')
f1.to_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f1.pkl')
f3.to_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f3.pkl')
化学成分列_序列化 = pd.Series(化学成分列)
化学成分列_序列化.to_pickle('/Users/mac/pythonproject/古代玻璃制品分析/chem_columns.pkl')

print("\n✅ 预处理完成，数据已保存")

# 输出数据概览
print("\n" + "=" * 60)
print("数据概览:")
print(f"  表单1（基本信息）: {len(f1)} 件文物")
print(f"  表单2（已分类成分）: {len(f2)} 个采样点 (有效: {f2['数据有效'].sum()})")
print(f"    高钾玻璃: {(f2['类型'] == '高钾').sum()} 个采样点")
print(f"    铅钡玻璃: {(f2['类型'] == '铅钡').sum()} 个采样点")
print(f"  表单3（未分类）: {len(f3)} 件文物")
