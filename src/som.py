"""
A small Self-Organizing Map + Ward clustering, written in plain numpy.

Why not MiniSom/scikit-learn? Your laptop blocks pip.exe, and this keeps the whole case study
running with only numpy/pandas/matplotlib. The algorithm is exactly the one in Kern et al. (2011):
  1. find the Best Matching Unit (closest node)
  2. move the BMU and its grid neighbours towards the sample
  3. shrink learning rate and neighbourhood over time
Then the trained nodes are grouped with Ward linkage -> each group = one plant state.
"""
import json
import numpy as np


class SOM:
    def __init__(self, rows, cols, dim, seed=0):
        self.rows, self.cols, self.dim = rows, cols, dim
        self.rng = np.random.default_rng(seed)
        # grid position of every node, hexagon-free rectangular grid
        self.pos = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype=float)
        self.W = None                                   # node weights (n_nodes x dim)

    # -------------------------------------------------------------- training
    def init_pca(self, X):
        """Start the map spread along the two main directions of the data (faster, more stable)."""
        mu = X.mean(0)
        _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
        sd = s[:2] / np.sqrt(len(X))
        a = np.linspace(-1, 1, self.rows)[:, None, None] * sd[0] * vt[0]
        b = np.linspace(-1, 1, self.cols)[None, :, None] * sd[1] * vt[1]
        self.W = (mu + a + b).reshape(-1, self.dim)

    def train(self, X, iterations=5000, lr0=0.5, sigma0=None):
        if self.W is None:
            self.init_pca(X)
        sigma0 = sigma0 or max(self.rows, self.cols) / 2
        for t in range(iterations):
            frac = t / iterations
            lr = lr0 * (0.01 / lr0) ** frac                    # learning rate: 0.5 -> 0.01
            sigma = sigma0 * (0.5 / sigma0) ** frac            # neighbourhood: half map -> 0.5 node
            x = X[self.rng.integers(len(X))]
            bmu = np.argmin(((self.W - x) ** 2).sum(1))       # 1. best matching unit
            d2 = ((self.pos - self.pos[bmu]) ** 2).sum(1)      # grid distance to the BMU
            h = np.exp(-d2 / (2 * sigma ** 2))                 # 2. neighbourhood function
            self.W += lr * h[:, None] * (x - self.W)           # 3. move nodes towards x
        return self

    # -------------------------------------------------------------- using the map
    def bmu(self, X):
        X = np.atleast_2d(X)
        d = ((X[:, None, :] - self.W[None, :, :]) ** 2).sum(2)
        return d.argmin(1), np.sqrt(d.min(1))                 # node index, distance (= novelty)

    def quantization_error(self, X):
        return float(self.bmu(X)[1].mean())

    def topographic_error(self, X):
        d = ((X[:, None, :] - self.W[None, :, :]) ** 2).sum(2)
        best2 = np.argsort(d, 1)[:, :2]
        gap = np.abs(self.pos[best2[:, 0]] - self.pos[best2[:, 1]]).max(1)
        return float((gap > 1).mean())                         # 2nd-best node not a neighbour

    def u_matrix(self):
        """Mean distance of each node to its grid neighbours. High = border between groups."""
        U = np.zeros(len(self.W))
        for i, p in enumerate(self.pos):
            nb = np.where(np.abs(self.pos - p).sum(1) == 1)[0]
            U[i] = np.linalg.norm(self.W[nb] - self.W[i], axis=1).mean()
        return U.reshape(self.rows, self.cols)


# ------------------------------------------------------------------ Ward clustering of the nodes
def ward(W, k, connect_pos=None):
    """Merge nodes step by step, always the two groups whose merge adds the least spread,
    until k groups remain. If connect_pos is given, only grid neighbours may merge,
    so every state is one connected area on the map (easier to read)."""
    groups = {i: [i] for i in range(len(W))}
    def cost(a, b):
        ga, gb = W[groups[a]], W[groups[b]]
        na, nb = len(ga), len(gb)
        return na * nb / (na + nb) * ((ga.mean(0) - gb.mean(0)) ** 2).sum()
    def touching(a, b):
        if connect_pos is None:
            return True
        pa, pb = connect_pos[groups[a]], connect_pos[groups[b]]
        return (np.abs(pa[:, None, :] - pb[None, :, :]).sum(2) == 1).any()
    while len(groups) > k:
        keys = list(groups)
        best, pair = np.inf, None
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if touching(a, b):
                    c = cost(a, b)
                    if c < best:
                        best, pair = c, (a, b)
        a, b = pair
        groups[a] += groups.pop(b)
    label = np.zeros(len(W), dtype=int)
    for new, members in enumerate(sorted(groups.values(), key=min)):
        label[members] = new
    return label


def silhouette(X, labels):
    """Mean silhouette: +1 = clearly in its own cluster, 0 = on a border, <0 = wrong cluster."""
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(2))
    s = []
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() <= 1:
            s.append(0.0); continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, labels == l].mean() for l in set(labels) if l != labels[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


# ------------------------------------------------------------------ save / load for the online part
def save_model(path, som, lo, hi, features, log_feats, node_state, state_names, setpoints, nov_limit):
    json.dump({"rows": som.rows, "cols": som.cols, "W": som.W.tolist(), "lo": lo.tolist(),
               "hi": hi.tolist(), "features": features, "log_features": log_feats,
               "node_state": node_state.tolist(), "state_names": state_names,
               "setpoints": setpoints, "novelty_limit": nov_limit}, open(path, "w"), indent=1)


def load_model(path):
    m = json.load(open(path))
    som = SOM(m["rows"], m["cols"], len(m["features"]))
    som.W = np.array(m["W"])
    m["som"], m["lo"], m["hi"] = som, np.array(m["lo"]), np.array(m["hi"])
    m["node_state"] = np.array(m["node_state"])
    return m
