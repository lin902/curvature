import os
import time
import torch
import numpy as np
import networkx as nx
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_distances
import matplotlib.pyplot as plt

# 可选：POT for wasserstein distance
try:
    import ot  # pip install pot
    HAS_OT = True
except:
    HAS_OT = False
from scipy.optimize import linprog

# 1) 加载 Qwen2.5-1.5B 的 tokenizer 和词嵌入矩阵（token embedding）
model_name = "Qwen/Qwen2.5-1.5B"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# 为节省显存，只加载权重到 CPU，然后只取 embedding 矩阵
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    low_cpu_mem_usage=True,
    device_map={"": "cpu"},
    trust_remote_code=True
)
# Qwen2.5 的词嵌入参数名通常为 model.transformer.wte / model.model.embed_tokens 等
# 这里尝试自动查找 embedding 参数
def find_embedding_matrix(model):
    # 常见名称优先
    for name in ["model.embed_tokens", "transformer.wte", "transformer.embed_tokens", "model.transformer.wte"]:
        mod = model
        ok = True
        for attr in name.split("."):
            if hasattr(mod, attr):
                mod = getattr(mod, attr)
            else:
                ok = False
                break
        if ok and hasattr(mod, "weight"):
            return mod.weight.detach().cpu()
    # 兜底：遍历参数名中包含 "embed" 的模块
    for n, p in model.named_parameters():
        if "embed" in n and p.dim() == 2:
            return p.detach().cpu()
    raise RuntimeError("Could not locate embedding matrix")

emb_matrix = find_embedding_matrix(model)  # shape: [vocab_size, d_model]
vocab_size, d_model = emb_matrix.shape
print("Embedding shape:", emb_matrix.shape)

# 2) 从 GSM8K 提取出现的词，或示例：人工构造文本，取得词级 token 集合
# 你可以使用 datasets 加载 gsm8k 并拼接文本。这里用一个示例列表：
texts = [
    "Carlos is planting a lemon tree. The tree will cost $90 to plant. Each year it will grow 7 lemons, which he can sell for $1.5 each. It costs $3 a year to water and feed the tree. How many years will it take before he starts earning money on the lemon tree?",
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?"
]

# 对文本分词，收集词 ID（你也可以去重/按频率采样）
token_ids = []
for t in texts:
    ids = tokenizer(t, add_special_tokens=False)["input_ids"]
    token_ids.extend(ids)
# 去重（按你的需求可不去重；若要覆盖更多词汇可不去重）
unique_ids = list(sorted(set(token_ids)))

# 可选：限制规模，避免 O(N^3) 过大
max_nodes = 5000
node_ids = unique_ids[:max_nodes]
X = emb_matrix[node_ids].numpy()  # [N, d_model]
N = X.shape[0]
print("Using nodes:", N)

# 3) 构建 k-NN 图（局部欧氏近似），边权为欧氏或余弦距离
k = 5 # 可调：局部性与连通性折中
metric = "cosine"  # "euclidean" 或 "cosine"
if metric == "cosine":
    # 余弦距离：先归一化向量更稳定
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    nbrs = NearestNeighbors(n_neighbors=min(k+1, N), algorithm="auto", metric="cosine").fit(X_norm)
    dist, idx = nbrs.kneighbors(X_norm)
else:
    nbrs = NearestNeighbors(n_neighbors=min(k+1, N), algorithm="auto", metric="euclidean").fit(X)
    dist, idx = nbrs.kneighbors(X)

# idx[:,0] 是自身，去掉
idx = idx[:, 1:]
dist = dist[:, 1:]

# 4) 构建图：节点是 token（node_ids 映射回真实 vocab），边权为距离
G = nx.Graph()
for i in range(N):
    G.add_node(i)

for i in range(N):
    for jpos, j in enumerate(idx[i]):
        j = int(j)
        w = float(dist[i, jpos])
        if i == j:
            continue
        # 无向图保持对称最小权
        if G.has_edge(i, j):
            if w < G[i][j]["weight"]:
                G[i][j]["weight"] = w
        else:
            G.add_edge(i, j, weight=w)

print("Graph: |V|={}, |E|={}".format(G.number_of_nodes(), G.number_of_edges()))

# 5) 全局测地距离：对相邻点用边权；对非相邻点用最短路（建议 Dijkstra/Johnson，Floyd-Warshall 仅适合 N 很小）
# 为了效率，这里只需要边上的 d(i,j)（ORC 只对边计算），因此直接用边权（相邻边 d=weight）
# 若你坚持用更精确的全局距离，可在 ORC 中需要时调用 nx.single_source_dijkstra_path_length
use_global_shortest = False  # 若 True，在 ORC 计算时用 Dijkstra 取 d(i,j)，适合加权图

def graph_distance(i, j):
    if G.has_edge(i, j):
        return G[i][j]["weight"]
    if not use_global_shortest:
        # 无边时返回最短路；但这回非常慢，建议关闭或仅按需调用
        # 这里给出演示实现：
        try:
            return nx.shortest_path_length(G, i, j, weight="weight")
        except nx.NetworkXNoPath:
            return np.inf
    else:
        # 更稳定的方式：预先跑 Johnson 得到全部对最短路，或每对边临时跑一次 Dijkstra
        try:
            return nx.shortest_path_length(G, i, j, weight="weight")
        except nx.NetworkXNoPath:
            return np.inf

# 6) 定义一步随机游走的邻域分布 μ_i（均匀分布）
def mu_for_node(i):
    nbrs = list(G.neighbors(i))
    deg = len(nbrs)
    if deg == 0:
        return {}, []  # 孤立点
    p = 1.0 / deg
    dist_dict = {n: p for n in nbrs}
    return dist_dict, nbrs  # 返回字典与邻居列表

# 7) 计算两个邻域分布的 1-Wasserstein 距离（在图度量下）
# 为了效率，只用邻域诱导的局部子图上的最短路距离矩阵
def wasserstein_on_graph(i, j):
    mu_i, Ni = mu_for_node(i)
    mu_j, Nj = mu_for_node(j)
    if len(Ni) == 0 or len(Nj) == 0:
        return 0.0  # 或者跳过
    # 计算成本矩阵 C (|Ni| x |Nj|)，元素为图上的最短路距离
    # 由于 Ni, Nj 都是一跳邻居，通常只需很小的局部最短路，直接调用最短路长度
    C = np.zeros((len(Ni), len(Nj)), dtype=np.float64)
    for a, na in enumerate(Ni):
        # 单源最短路（局部）：这里简单起见直接 shortest_path_length
        # 如果速度瓶颈，可改为从 na 跑一次单源 Dijkstra 缓存结果
        lengths = nx.single_source_dijkstra_path_length(G, na, weight="weight")
        for b, nb in enumerate(Nj):
            C[a, b] = lengths.get(nb, np.inf)
    ai = np.array([mu_i[n] for n in Ni], dtype=np.float64)  # sum=1
    bj = np.array([mu_j[n] for n in Nj], dtype=np.float64)  # sum=1

    # 用最优传输算 W1
    if HAS_OT:
        # POT 的 emd2 计算的是最小总成本，返回标量
        return ot.emd2(ai, bj, C)
    else:
        # 线性规划备用：min <C, T> s.t. T 1 = ai, T^T 1 = bj, T >= 0
        # 向量化变量 T 的形状为 (len(Ni) * len(Nj),)
        A_eq = []
        b_eq = []
        # 行约束：每行和 = ai
        for a in range(len(Ni)):
            row = np.zeros(len(Ni) * len(Nj))
            row[a * len(Nj):(a + 1) * len(Nj)] = 1.0
            A_eq.append(row)
            b_eq.append(ai[a])
        # 列约束：每列和 = bj
        for b in range(len(Nj)):
            col = np.zeros(len(Ni) * len(Nj))
            col[b::len(Nj)] = 1.0
            A_eq.append(col)
            b_eq.append(bj[b])
        A_eq = np.stack(A_eq, axis=0)
        b_eq = np.array(b_eq, dtype=np.float64)
        c = C.reshape(-1)
        bounds = [(0, None)] * (len(Ni) * len(Nj))
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            # 退化情况：返回一个大数或近似
            return float(np.inf)
        return float(res.fun)

# 8) 计算图上每条边的 ORC：κ(i,j) = 1 − W1(μ_i, μ_j) / d(i,j)
def compute_orc_for_edges(G, sample_edges=None, max_edges=5000):
    curvatures = []
    edges = list(G.edges()) if sample_edges is None else sample_edges
    if sample_edges is None and len(edges) > max_edges:
        # 随机抽样，避免过慢
        rng = np.random.default_rng(1234)
        edges = [edges[i] for i in rng.choice(len(edges), size=max_edges, replace=False)]
    for (i, j) in edges:
        dij = G[i][j]["weight"]  # 邻接边的 d(i,j) = 边权（局部欧式近似）
        if not np.isfinite(dij) or dij <= 0:
            continue
        W1 = wasserstein_on_graph(i, j)
        if not np.isfinite(W1):
            continue
        kappa = 1.0 - (W1 / dij)
        curvatures.append(kappa)
    return np.array(curvatures, dtype=np.float64)

curv = compute_orc_for_edges(G, max_edges=2000)
print("Computed ORC on edges:", curv.shape, "mean=", np.nanmean(curv), "median=", np.nanmedian(curv))

# 9) 可视化
plt.figure(figsize=(6,4))
plt.hist(curv, bins=60, density=True, alpha=0.8, color="#377eb8")
plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
plt.ylabel("Density")
plt.title("ORC on Qwen2.5-1.5B token embeddings (GSM8K samples)")
plt.tight_layout()

# 添加保存图像的代码
import os
save_dir = "./curvature_results"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "orc_curvature_histogram"+time.strftime("_%Y%m%d_%H%M%S")+".png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"图像已保存至: {save_path}")

plt.show()