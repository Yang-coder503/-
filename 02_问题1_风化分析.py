"""
古代玻璃制品的成分分析与鉴别 — 问题1：风化分析
===============================================
分析内容：
  1. 风化与玻璃类型、纹饰、颜色的关系（独立性检验）
  2. 风化前后化学成分含量的统计规律
  3. 基于风化点检测数据预测风化前化学成分含量
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu, f_oneway
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
import warnings
warnings.filterwarnings('ignore')

# ========== 加载预处理数据 ==========
f1 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f1.pkl')
f2 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f2.pkl')
化学成分列 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/chem_columns.pkl').tolist()

# 只使用有效数据
f2_valid = f2[f2['数据有效']].copy()

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

输出目录 = '/Users/mac/pythonproject/古代玻璃制品分析/'

print("=" * 70)
print("问题1：玻璃文物表面风化与其类型、纹饰和颜色的关系")
print("=" * 70)

# ========== 1.1 风化与类型、纹饰、颜色的关系 ==========
print("\n" + "-" * 50)
print("1.1 风化与类型、纹饰、颜色的独立性检验")
print("-" * 50)

分析变量 = [('类型', '类型'), ('纹饰', '纹饰'), ('颜色', '颜色')]
结果存放 = []

for 变量名, 显示名 in 分析变量:
    # 剔除颜色缺失的行
    if 变量名 == '颜色':
        df_temp = f1.dropna(subset=['颜色'])
    else:
        df_temp = f1

    交叉表 = pd.crosstab(df_temp[变量名], df_temp['表面风化'])
    chi2, p值, dof, 期望 = chi2_contingency(交叉表)

    print(f"\n  变量: {显示名}")
    print(f"  卡方统计量: {chi2:.4f}")
    print(f"  p值: {p值:.6f}")
    print(f"  自由度: {dof}")
    print(f"  结论: {'存在显著关联 (p<0.05)' if p值 < 0.05 else '无显著关联 (p>=0.05)'}")

    结果存放.append({
        '变量': 显示名,
        '卡方统计量': round(chi2, 4),
        'p值': round(p值, 6),
        '自由度': dof,
        '结论': '显著相关' if p值 < 0.05 else '无显著相关'
    })

# ========== 1.2 风化前后化学成分统计规律 ==========
print("\n" + "-" * 50)
print("1.2 风化前后化学成分含量的统计规律")
print("-" * 50)

# 按类型分组分析风化影响
for 类型 in ['高钾', '铅钡']:
    print(f"\n  ▸ {类型}玻璃")

    子集 = f2_valid[f2_valid['类型'] == 类型]
    风化组 = 子集[子集['表面风化'] == '风化']
    无风化组 = 子集[子集['表面风化'] == '无风化']

    if len(风化组) < 3 or len(无风化组) < 3:
        print(f"    样本量不足，跳过")
        continue

    差异结果 = []
    for col in 化学成分列:
        风化数据 = 风化组[col].dropna().values
        无风化数据 = 无风化组[col].dropna().values

        if len(风化数据) < 3 or len(无风化数据) < 3:
            continue

        风化均值 = np.mean(风化数据)
        无风化均值 = np.mean(无风化数据)
        变化 = 风化均值 - 无风化均值

        # Mann-Whitney U检验（小样本非参数检验）
        try:
            u_stat, p_val = mannwhitneyu(风化数据, 无风化数据, alternative='two-sided')
            sig = '显著' if p_val < 0.05 else '不显著'
        except:
            u_stat, p_val, sig = np.nan, np.nan, '无法检验'

        差异结果.append({
            '成分': col,
            '无风化均值': round(无风化均值, 2),
            '风化均值': round(风化均值, 2),
            '变化量': round(变化, 2),
            '变化方向': '↑ 增加' if 变化 > 0 else '↓ 减少',
            'p值': round(p_val, 4) if not np.isnan(p_val) else np.nan,
            '显著性': sig
        })

    df_差异 = pd.DataFrame(差异结果)
    # 按变化量绝对值排序
    df_差异['变化绝对值'] = df_差异['变化量'].abs()
    df_差异 = df_差异.sort_values('变化绝对值', ascending=False).drop('变化绝对值', axis=1)
    print(f"    风化组 n={len(风化组)}, 无风化组 n={len(无风化组)}")
    print(df_差异.to_string(index=False))

    # 保存到CSV
    df_差异.to_csv(f'{输出目录}风化影响_{类型}.csv', index=False, encoding='utf-8-sig')

# ========== 1.3 风化前化学成分含量预测 ==========
print("\n" + "-" * 50)
print("1.3 基于风化点数据预测风化前化学成分含量")
print("-" * 50)

# 思路：对于同时有"风化点"和"同一文物未风化点"的数据，
# 建立回归模型预测风化前的成分值
# 或者使用统计方法：以无风化样本为基准建立预测模型

for 类型 in ['高钾', '铅钡']:
    print(f"\n  ▸ {类型}玻璃风化前成分预测模型")

    数据 = f2_valid[f2_valid['类型'] == 类型].copy()

    # 使用无风化样本作为基准（目标值），风化样本作为输入
    无风化 = 数据[数据['表面风化'] == '无风化']
    风化 = 数据[数据['表面风化'] == '风化']

    if len(无风化) < 5 or len(风化) < 3:
        print(f"    样本量不足 (无风化={len(无风化)}, 风化={len(风化)})，跳过建模")
        continue

    # 对于每种成分，用其他成分预测该成分
    预测结果 = []
    for target_col in 化学成分列:
        # 用风化组数据，使用其他成分预测目标成分
        特征列 = [c for c in 化学成分列 if c != target_col]

        # 准备训练数据（无风化样本）- 只要求目标列有值，特征列NaN填0
        训练数据 = 无风化[特征列 + [target_col]].copy()
        # 只保留目标列非空的样本
        训练数据 = 训练数据.dropna(subset=[target_col])
        if len(训练数据) < 5:
            continue

        X_train = 训练数据[特征列].fillna(0).values
        y_train = 训练数据[target_col].values

        # 随机森林回归
        rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)

        # 交叉验证评估
        kf = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
        try:
            cv_scores = cross_val_score(rf, X_train, y_train, cv=kf, scoring='r2')
            r2_mean = cv_scores.mean()
        except:
            r2_mean = np.nan

        # 用全部无风化数据训练
        rf.fit(X_train, y_train)

        # 对风化样本进行预测（预测风化前的值）
        风化数据 = 风化[特征列].fillna(0)
        预测值 = rf.predict(风化数据)

        预测结果.append({
            '目标成分': target_col,
            'R2交叉验证': r2_mean if not np.isnan(r2_mean) else -999,
            '无风化样本量': len(训练数据)
        })

    df_预测 = pd.DataFrame(预测结果)
    print(f"    各成分预测模型表现（按R²排序）:")
    if len(df_预测) > 0:
        df_预测 = df_预测.sort_values('R2交叉验证', ascending=False)
        df_预测['R2交叉验证'] = df_预测['R2交叉验证'].apply(
            lambda x: 'N/A' if x == -999 else round(x, 3))
        print(df_预测.head(10).to_string(index=False))
    else:
        print("    无足够样本进行预测建模")

    # 保存
    df_预测.to_csv(f'{输出目录}风化前预测_{类型}.csv', index=False, encoding='utf-8-sig')


# ========== 保存可视化图表 ==========
# 1. 风化与类型交叉表热力图
plt.figure(figsize=(8, 5))
交叉表_类型 = pd.crosstab(f1['类型'], f1['表面风化'])
sns.heatmap(交叉表_类型, annot=True, fmt='d', cmap='YlOrRd', cbar=True)
plt.title('玻璃类型与表面风化关系', fontsize=14)
plt.tight_layout()
plt.savefig(f'{输出目录}图1_类型与风化关系.png', dpi=150)
plt.close()

# 2. 风化与纹饰交叉表热力图
plt.figure(figsize=(8, 5))
交叉表_纹饰 = pd.crosstab(f1['纹饰'], f1['表面风化'])
sns.heatmap(交叉表_纹饰, annot=True, fmt='d', cmap='YlOrRd', cbar=True)
plt.title('纹饰与表面风化关系', fontsize=14)
plt.tight_layout()
plt.savefig(f'{输出目录}图2_纹饰与风化关系.png', dpi=150)
plt.close()

# 3. 不同类型风化和无风化样本的关键成分对比箱线图
for 类型 in ['高钾', '铅钡']:
    子集 = f2_valid[f2_valid['类型'] == 类型]
    # 选取主要成分
    main_cols = [c for c in 化学成分列 if 子集[c].notna().sum() > len(子集) * 0.5]
    数据_melt = pd.melt(子集, id_vars=['表面风化'], value_vars=main_cols,
                        var_name='成分', value_name='含量(%)')

    plt.figure(figsize=(14, 6))
    sns.boxplot(data=数据_melt, x='成分', y='含量(%)', hue='表面风化')
    plt.xticks(rotation=45, ha='right')
    plt.title(f'{类型}玻璃 — 风化与无风化样本成分对比', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{输出目录}图3_{类型}_风化对比箱线图.png', dpi=150)
    plt.close()

print(f"\n✅ 问题1分析完成，可视化已保存至 {输出目录}")
