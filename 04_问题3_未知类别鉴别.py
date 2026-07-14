"""
古代玻璃制品的成分分析与鉴别 — 问题3：未知类别鉴别
===================================================
分析内容：
  对附件表单3中8件未知类别玻璃文物进行类型鉴别
  使用：KNN、随机森林、逻辑回归等分类器进行集成判断
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ========== 加载数据 ==========
f2 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f2.pkl')
f3 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/processed_f3.pkl')
化学成分列 = pd.read_pickle('/Users/mac/pythonproject/古代玻璃制品分析/chem_columns.pkl').tolist()

f2_valid = f2[f2['数据有效']].copy()

输出目录 = '/Users/mac/pythonproject/古代玻璃制品分析/'

print("=" * 70)
print("问题3：未知类别玻璃文物的类型鉴别")
print("=" * 70)

# ========== 3.1 构建训练数据 ==========
# 对每个文物采样点取均值，得到每个文物的成分特征
# 或者直接用采样点级别的数据

print("\n  ▸ 准备训练数据...")

# 使用采样点级别的数据进行训练
X_train = f2_valid[化学成分列].fillna(0).values
y_train = f2_valid['类型'].values  # '高钾' 或 '铅钡'

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 准备测试数据（表单3）
# 表单3的结构：文物编号, 表面风化, 成分...
print(f"  ▸ 表单3的列: {list(f3.columns)}")
X_test = f3[化学成分列].fillna(0).values
X_test_scaled = scaler.transform(X_test)

# ========== 3.2 多种分类器集成 ==========
print("\n  ▸ 训练多种分类模型进行集成预测...")

分类器 = {
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    '随机森林': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
}

# 交叉验证评估
print("\n  模型交叉验证表现 (5折):")
cv_results = {}
for name, clf in 分类器.items():
    # 使用分层抽样
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_train_scaled, y_train, cv=skf, scoring='accuracy')
    cv_results[name] = scores.mean()
    print(f"    {name}: 准确率 = {scores.mean():.3f} (±{scores.std():.3f})")

# 训练并预测
预测结果 = pd.DataFrame()
预测结果['文物编号'] = f3['文物编号']
预测结果['表面风化'] = f3['表面风化']

all_probs = {}
for name, clf in 分类器.items():
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    # 获取概率
    if hasattr(clf, 'predict_proba'):
        probs = clf.predict_proba(X_test_scaled)
        高钾_idx = np.where(clf.classes_ == '高钾')[0][0]
        铅钡_idx = np.where(clf.classes_ == '铅钡')[0][0]
        预测结果[f'{name}_预测'] = y_pred
        预测结果[f'{name}_高钾概率'] = probs[:, 高钾_idx].round(3)
        预测结果[f'{name}_铅钡概率'] = probs[:, 铅钡_idx].round(3)
    else:
        预测结果[f'{name}_预测'] = y_pred
        预测结果[f'{name}_高钾概率'] = np.nan
        预测结果[f'{name}_铅钡概率'] = np.nan

# ========== 3.3 集成投票 ==========
print("\n  ▸ 集成投票结果:")

# 多数投票确定最终类型
模型列 = [c for c in 预测结果.columns if c.endswith('_预测')]
def 多数投票(row):
    votes = row[模型列].values
    高钾票 = sum(votes == '高钾')
    铅钡票 = sum(votes == '铅钡')
    if 高钾票 > 铅钡票:
        return '高钾', 高钾票 / len(votes)
    elif 铅钡票 > 高钾票:
        return '铅钡', 铅钡票 / len(votes)
    else:
        return '不确定', 0.5

投票结果 = 预测结果.apply(lambda r: 多数投票(r), axis=1)
预测结果['最终类型'], 预测结果['投票一致性'] = zip(*投票结果)

print(预测结果[['文物编号', '表面风化', '最终类型', '投票一致性']].to_string(index=False))

# 详细输出每个模型的预测
print("\n  ▸ 各模型详细预测:")
print(预测结果.to_string(index=False))

# ========== 3.4 基于成分特征的直接判断 ==========
print("\n  ▸ 基于关键成分的特征分析:")

# 已知：高钾玻璃K2O高、PbO/BaO低；铅钡玻璃PbO/BaO高、K2O低
关键成分 = ['氧化钾(K2O)', '氧化铅(PbO)', '氧化钡(BaO)']
for _, row in f3.iterrows():
    kid = row['文物编号']
    k2o = row.get('氧化钾(K2O)', 0) or 0
    pbo = row.get('氧化铅(PbO)', 0) or 0
    bao = row.get('氧化钡(BaO)', 0) or 0
    print(f"\n    {kid}: K2O={k2o:.2f}%, PbO={pbo:.2f}%, BaO={bao:.2f}%")
    # 逻辑判断
    if pbo > 1 or bao > 1:
        print(f"    → 倾向: 铅钡玻璃 (PbO/BaO含量高)")
    if k2o > 3:
        print(f"    → 倾向: 高钾玻璃 (K2O含量高)")

# 保存结果
预测结果.to_csv(f'{输出目录}未知文物分类结果.csv', index=False, encoding='utf-8-sig')

# 可视化：未知样本在PCA空间中的位置
所有数据 = np.vstack([X_train_scaled, X_test_scaled])
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
所有数据_pca = pca.fit_transform(所有数据)

plt.figure(figsize=(10, 8))
训练数据_pca = 所有数据_pca[:len(X_train)]
测试数据_pca = 所有数据_pca[len(X_train):]

颜色映射 = {'高钾': '#E74C3C', '铅钡': '#3498DB'}
for t in ['高钾', '铅钡']:
    mask = y_train == t
    plt.scatter(训练数据_pca[mask, 0], 训练数据_pca[mask, 1],
                c=颜色映射[t], label=f'{t} (已知)', s=50, alpha=0.6, edgecolors='w', linewidth=0.5)

plt.scatter(测试数据_pca[:, 0], 测试数据_pca[:, 1],
            c='#F39C12', marker='D', s=80, label='未知 (表单3)', edgecolors='k', linewidth=1)

# 标注未知样本编号
for i, kid in enumerate(f3['文物编号']):
    plt.annotate(kid, (测试数据_pca[i, 0], 测试数据_pca[i, 1]),
                 fontsize=9, fontweight='bold',
                 xytext=(5, 5), textcoords='offset points')

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
plt.title('未知玻璃文物分类 — PCA空间可视化', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{输出目录}图6_未知文物分类_PCA.png', dpi=150)
plt.close()

print(f"\n✅ 问题3分析完成，分类结果已保存")
