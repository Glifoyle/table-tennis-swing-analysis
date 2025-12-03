import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from minisom import MiniSom

# ==========================
# 1. 造一点“假乒乓球特征数据”
# ==========================

np.random.seed(42)

n_expert = 120
n_beginner = 120
n_features = 6  # 假设有 6 个动作特征

# 假设“专家”的动作特征大致分布（均值 + 一点随机扰动）
expert_mean = np.array([
    10.0,   # 拍速高
    40.0,   # 躯干旋转角度大
    25.0,   # 引拍距离适中偏长
    15.0,   # 重心前移明显
    8.0,    # 手腕鞭打充分
    5.0,    # 击球点离身体适中
])
expert_std = np.array([2, 5, 4, 3, 2, 1])

expert_data = np.random.normal(loc=expert_mean, scale=expert_std, size=(n_expert, n_features))

# 假设“初学者”的动作特征大致分布
beginner_mean = np.array([
    6.0,    # 拍速低
    20.0,   # 躯干旋转角度小
    15.0,   # 引拍距离偏短
    5.0,    # 重心前移不足
    4.0,    # 手腕鞭打不足
    7.0,    # 击球点更贴近身体（可能更被动）
])
beginner_std = np.array([2.5, 6, 5, 4, 3, 1.5])

beginner_data = np.random.normal(loc=beginner_mean, scale=beginner_std, size=(n_beginner, n_features))

# 合并数据
X = np.vstack([expert_data, beginner_data])   # shape = (240, 6)
y = np.array([1]*n_expert + [0]*n_beginner)   # 1 = expert, 0 = beginner

# ==========================
# 2. 先做标准化 + PCA（可选但推荐）
# ==========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 让每个特征均值为 0，方差为 1

# 先做一个 PCA，看看方差贡献度
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("PCA 各主成分方差贡献度：", pca.explained_variance_ratio_)
print("累计贡献度：", pca.explained_variance_ratio_.sum())

# 画一下 PCA 的 2D 散点图
plt.figure()
plt.title("PCA: Expert vs Beginner")
plt.scatter(
    X_pca[y == 1, 0], X_pca[y == 1, 1],
    alpha=0.7, label="Expert"
)
plt.scatter(
    X_pca[y == 0, 0], X_pca[y == 0, 1],
    alpha=0.7, label="Beginner"
)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.grid(True)
plt.tight_layout()

# ==========================
# 3. 用 SOM 做“动作地图”
# ==========================

# 这里我直接用 X_scaled （6 维），不先 PCA 到低维，
# 实战中也可以先 PCA 到 3~5 维再喂进 SOM。
input_len = X_scaled.shape[1]

som_size_x = 12   # SOM 网格的横向尺寸
som_size_y = 12   # SOM 网格的纵向尺寸

som = MiniSom(
    x=som_size_x, y=som_size_y,
    input_len=input_len,
    sigma=1.5,           # 邻域范围
    learning_rate=0.5,   # 学习率
    neighborhood_function='gaussian',
    random_seed=42
)

som.random_weights_init(X_scaled)
print("开始训练 SOM...")
som.train_random(X_scaled, num_iteration=2000)  # 迭代次数可以再多一点

print("SOM 训练完成。")

# ==========================
# 4. 看看“专家 vs 初学者”在地图上占的地盘
# ==========================

# 统计每个格子里专家 / 初学者的数量
expert_count = np.zeros((som_size_x, som_size_y))
beginner_count = np.zeros((som_size_x, som_size_y))

for xi, label in zip(X_scaled, y):
    # 找到这个样本映射到 SOM 上的哪个格子（BMU）
    w_x, w_y = som.winner(xi)
    if label == 1:  # expert
        expert_count[w_x, w_y] += 1
    else:
        beginner_count[w_x, w_y] += 1

# 画 2 张热力图：一个专家密度，一个初学者密度
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Expert density on SOM")
plt.imshow(expert_count.T, origin='lower')
plt.colorbar(label="count")
plt.xlabel("SOM x")
plt.ylabel("SOM y")

plt.subplot(1, 2, 2)
plt.title("Beginner density on SOM")
plt.imshow(beginner_count.T, origin='lower')
plt.colorbar(label="count")
plt.xlabel("SOM x")
plt.ylabel("SOM y")

plt.tight_layout()

# ==========================
# 5. 额外：画一张 U-matrix（邻居距离），看看地图结构
# ==========================

u_matrix = som.distance_map()  # 每个格子与邻居的平均距离
plt.figure()
plt.title("SOM U-matrix (distance map)")
plt.imshow(u_matrix.T, origin='lower')
plt.colorbar(label="average neighbor distance")
plt.xlabel("SOM x")
plt.ylabel("SOM y")
plt.tight_layout()

plt.show()
