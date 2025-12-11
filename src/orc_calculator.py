import numpy as np
import networkx as nx
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linprog

# 可选：POT for wasserstein distance
try:
    import ot  # pip install pot
    HAS_OT = True
except:
    HAS_OT = False

class ORCCalculator:
    def __init__(self, k=5, metric="cosine", max_nodes=5000):
        self.k = k  # k-NN参数
        self.metric = metric  # 距离度量
        self.max_nodes = max_nodes  # 最大节点数
        self.graph = None  # 构建的图
    
    def build_graph(self, embeddings):
        """从嵌入向量构建k-NN图"""
        X = embeddings
        
        # 限制节点数量
        if X.shape[0] > self.max_nodes:
            rng = np.random.default_rng(1234)
            idx = rng.choice(X.shape[0], size=self.max_nodes, replace=False)
            X = X[idx]
        
        N = X.shape[0]
        
        # 构建k-NN图
        if self.metric == "cosine":
            X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            nbrs = NearestNeighbors(n_neighbors=min(self.k+1, N), algorithm="auto", metric="cosine").fit(X_norm)
            dist, idx = nbrs.kneighbors(X_norm)
        else:
            nbrs = NearestNeighbors(n_neighbors=min(self.k+1, N), algorithm="auto", metric="euclidean").fit(X)
            dist, idx = nbrs.kneighbors(X)
        
        # 移除自身节点
        idx = idx[:, 1:]
        dist = dist[:, 1:]
        
        # 构建图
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
        
        self.graph = G
        return G
    
    def mu_for_node(self, i):
        """定义一步随机游走的邻域分布μ_i"""
        if self.graph is None:
            raise ValueError("Graph not built yet")
        
        nbrs = list(self.graph.neighbors(i))
        deg = len(nbrs)
        if deg == 0:
            return {}, []  # 孤立点
        p = 1.0 / deg
        dist_dict = {n: p for n in nbrs}
        return dist_dict, nbrs  # 返回字典与邻居列表
    
    def wasserstein_on_graph(self, i, j):
        """计算两个邻域分布的1-Wasserstein距离"""
        if self.graph is None:
            raise ValueError("Graph not built yet")
        
        mu_i, Ni = self.mu_for_node(i)
        mu_j, Nj = self.mu_for_node(j)
        if len(Ni) == 0 or len(Nj) == 0:
            return 0.0  # 或者跳过
        
        # 计算成本矩阵C (|Ni| x |Nj|)，元素为图上的最短路距离
        C = np.zeros((len(Ni), len(Nj)), dtype=np.float64)
        for a, na in enumerate(Ni):
            lengths = nx.single_source_dijkstra_path_length(self.graph, na, weight="weight")
            for b, nb in enumerate(Nj):
                C[a, b] = lengths.get(nb, np.inf)
        
        ai = np.array([mu_i[n] for n in Ni], dtype=np.float64)  # sum=1
        bj = np.array([mu_j[n] for n in Nj], dtype=np.float64)  # sum=1
        
        # 用最优传输算W1
        if HAS_OT:
            return ot.emd2(ai, bj, C)
        else:
            # 线性规划备用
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
                return float(np.inf)
            return float(res.fun)
    
    def compute_orc(self, sample_edges=None, max_edges=5000):
        """计算图上每条边的ORC"""
        if self.graph is None:
            raise ValueError("Graph not built yet")
        
        curvatures = []
        edges = list(self.graph.edges()) if sample_edges is None else sample_edges
        
        if sample_edges is None and len(edges) > max_edges:
            # 随机抽样，避免过慢
            rng = np.random.default_rng(1234)
            edges = [edges[i] for i in rng.choice(len(edges), size=max_edges, replace=False)]
        
        for (i, j) in edges:
            dij = self.graph[i][j]["weight"]  # 邻接边的d(i,j) = 边权
            if not np.isfinite(dij) or dij <= 0:
                continue
            
            W1 = self.wasserstein_on_graph(i, j)
            if not np.isfinite(W1):
                continue
            
            kappa = 1.0 - (W1 / dij)
            curvatures.append(kappa)
        
        return np.array(curvatures, dtype=np.float64)