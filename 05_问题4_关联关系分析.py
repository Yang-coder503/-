"""
古代玻璃制品的成分分析与鉴别 — 问题4：化学成分关联关系分析
=========================================================
分析内容：
  1. 不同类别玻璃文物化学成分之间的相关性
  2. 不同类别之间化学成分关联关系的差异
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ========== 加载数据 ==========
f2 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f2.pkl')
化学成分列 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/chem_columns.pkl').tolist()
f2_valid = f2[f2['数据有效']].copy()

输出目录 = '/Users/mac/pythonproject/古代玻璃制品分析/'

print("=" * 70)
print("问题4：化学成分之间的关联关系分析")
print("=" * 70)

# ========== 4.1 各类别内部的相关性分析 ==========
print("\n" + "-" * 50)
print("4.1 各类别玻璃内部成分相关性")
print("-" * 50)

# 选择主要成分（缺失率较低）
主要成分 = [c for c in 化学成分列 if f2_valid[c].notna().sum() > len(f2_valid) * 0.4]
print(f"  分析的主要成分: {主要成分}")

for 类型 in ['高钾', '铅钡']:
    print(f"\n  ▸ {类型}玻璃 — 成分相关性矩阵")

    子集 = f2_valid[f2_valid['类型'] == 类型][主要成分].copy()

    # 计算相关性矩阵
    corr_matrix = 子集.corr(method='pearson')

    # 筛选显著相关（|r| > 0.5）
    strong_corr = []
    for i, col1 in enumerate(corr_matrix.columns):
        for j, col2 in enumerate(corr_matrix.columns):
            if i < j:
                r = corr_matrix.loc[col1, col2]
                if abs(r) > 0.5:
                    strong_corr.append({
                        '成分1': col1, '成分2': col2,
                        '相关系数(r)': round(r, 3),
                        '相关方向': '正相关' if r > 0 else '负相关'
                    })

    if strong_corr:
        df_corr = pd.DataFrame(strong_corr).sort_values('相关系数(r)', key=abs, ascending=False)
        print(f"    强相关 (|r|>0.5) 的成对成分:")
        print(df_corr.to_string(index=False))
    else:
        print("    未发现强相关成对成分")

    # 保存相关系数矩阵
    corr_matrix.round(3).to_csv(f'{输出目录}相关性矩阵_{类型}.csv', encoding='utf-8-sig')

    # 可视化相关性矩阵
    plt.figure(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, cbar_kws={'label': 'Pearson r'})
    plt.title(f'{类型}玻璃 — 化学成分相关性热力图', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{输出目录}图7_{类型}_相关性热力图.png', dpi=150, bbox_inches='tight')
    plt.close()

# ========== 4.2 不同类别间关联关系的差异比较 ==========
print("\n" + "-" * 50)
print("4.2 不同类别间化学成分关联关系的差异性比较")
print("-" * 50)

高钾数据 = f2_valid[f2_valid['类型'] == '高钾'][主要成分]
铅钡数据 = f2_valid[f2_valid['类型'] == '铅钡'][主要成分]

# 分别计算相关系数矩阵
高钾_corr = 高钾数据.corr(method='pearson')
铅钡_corr = 铅钡数据.corr(method='pearson')

# 比较相关性差异
print("\n  ▸ 两类玻璃相关性差异较大的成对成分:")
差异记录 = []
for i, col1 in enumerate(主要成分):
    for j, col2 in enumerate(主要成分):
        if i < j:
            r_hk = 高钾_corr.loc[col1, col2]
            r_qb = 铅钡_corr.loc[col1, col2]
            if np.isnan(r_hk) or np.isnan(r_qb):
                continue
            差异 = abs(r_hk - r_qb)
            if 差异 > 0.5:
                差异记录.append({
                    '成分1': col1, '成分2': col2,
                    '高钾_r': round(r_hk, 3),
                    '铅钡_r': round(r_qb, 3),
                    '差异': round(差异, 3),
                    '说明': f'高钾:{r_hk:+.2f}, 铅钡:{r_qb:+.2f}'
                })

if 差异记录:
    df_差异 = pd.DataFrame(差异记录).sort_values('差异', ascending=False)
    print(df_差异.to_string(index=False))
else:
    print("    未发现显著差异 (差异<0.5)")

# 相关性差异可视化
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
sns.heatmap(高钾_corr.round(2), annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, square=True, cbar_kws={'label': 'r'})
plt.title('高钾玻璃 — 成分相关性', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)

plt.subplot(1, 2, 2)
sns.heatmap(铅钡_corr.round(2), annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, square=True, cbar_kws={'label': 'r'})
plt.title('铅钡玻璃 — 成分相关性', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(fontsize=8)

plt.tight_layout()
plt.savefig(f'{输出目录}图8_两类玻璃相关性对比.png', dpi=150, bbox_inches='tight')
plt.close()

# 相关性差异热力图
plt.figure(figsize=(12, 10))
corr_diff = 高钾_corr - 铅钡_corr
sns.heatmap(corr_diff.round(2), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, cbar_kws={'label': 'Δr (高钾 - 铅钡)'})
plt.title('两类玻璃相关性差异 (高钾 − 铅钡)', fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(fontsize=9)
plt.tight_layout()
plt.savefig(f'{输出目录}图9_两类玻璃相关性差异.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅ 问题4分析完成")
