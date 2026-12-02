import torch
import math

import numpy as np
import os


def get_kth_largest_sample_norm(args, G_all: torch.Tensor, return_topk: bool = False):
    """
    根据全样本梯度矩阵 G_all 计算第 sqrt(d) 大的样本梯度范数。

    参数:
        G_all: torch.Tensor, 形状 [n, d]，全样本梯度矩阵
        return_topk: bool, 如果为 True，返回前 sqrt(d) 大的 norm 和索引

    返回:
        kth_norm: float, 第 sqrt(d) 大的样本梯度范数
        如果 return_topk=True, 还返回:
            topk_vals: torch.Tensor, 前 sqrt(d) 大的梯度范数 [k]
            topk_idx: torch.Tensor, 对应样本索引 [k]
    """
    # 样本数与参数总维度
    n, d = G_all.shape

    # 1. 计算每个样本的 L2 norm
    sample_norms = G_all.norm(p=2, dim=1)  # [n]

    # 2. 确定 k = sqrt(d)
    # U = 2 ** 15
    # k = int(math.sqrt(d) * math.log(math.log(U, 10),10))
    k = int(math.sqrt(d)/args.eps)
    k = min(k, n)  # 防止 k > n

    # 3. 找到第 k 大的样本梯度范数
    topk_vals, topk_idx = torch.topk(sample_norms, k)
    kth_norm = topk_vals[-1].item()

    if return_topk:
        return kth_norm, topk_vals, topk_idx
    else:
        return kth_norm
    

class DPNormPartitionedMax:
    """
    DP estimator of max l2 norm using geometric bins and Laplace counts.
    """

    def __init__(
        self,
        *,
        L,
        R,
        q = 2.0,
        epsilon = 0.1,
        beta = 0.1,
        use_scaling = False,
    ):
        # Basic checks
        if not (L > 0 and R > L):
            raise ValueError("Require 0 < L < R.")
        if not (q > 1.0):
            raise ValueError("q must be > 1.")
        if not (epsilon > 0):
            raise ValueError("epsilon must be > 0.")
        if not (0 < beta < 1):
            raise ValueError("beta must be in (0, 1).")


        # Public parameters
        self.L = float(L)
        self.R = float(R)
        self.q = float(q)
        self.epsilon = float(epsilon)
        self.beta = float(beta)
        self.use_scaling = use_scaling

        # Privacy for partitioning
        self.eps_part = self.epsilon
        if self.eps_part <= 0.0:
            raise ValueError("resulting epsilon must be > 0; check partition_frac.")

        # Geometric bin edges: [L, L*q, L*q^2, ..., R]
        self.k = int(math.ceil(math.log(self.R / self.L, self.q)))
        edges = [self.L * (self.q ** i) for i in range(self.k)] + [self.R]
        self._edges_cpu = np.array(edges, dtype=np.float64)

        # Noise scale and threshold for counts
        self._lap_scale = 1.0 / self.eps_part
        self._thresh = math.log(self.k / self.beta) / self.eps_part

        # Precompute for log base change
        self._inv_log_q = 1.0 / math.log(self.q)

    def _laplace_noise(self, k):
        return np.random.laplace(loc=0.0, scale=self._lap_scale, size=k)

    def forward(
        self,
        X,
        *,
        test = False,
        only_value = False,   # if True (and test=False) return just the float
        generator=None,
    ):
        # if X.ndim != 2:
        #     raise ValueError("X must be 2D (n, d).")
        edges = self._edges_cpu

        # Map rows to bin ids: floor(log_q(||x||/L))
        norms = X
        ratio = np.clip(norms / edges[0], np.finfo(float).tiny, None)
        domain_ids = np.floor(np.log(ratio) * self._inv_log_q).astype(int)
        domain_ids = np.clip(domain_ids, 0, self.k - 1)

        # Private counts
        domain_counts = np.bincount(domain_ids, minlength=self.k)
        noisy_domain_counts = domain_counts + self._laplace_noise(self.k)
        thresholds = [float(self._thresh)] * int(self.k)

        # Keep bins above threshold
        kept = np.nonzero(noisy_domain_counts >= self._thresh)[0]
        if kept.size > 0:
            m = int(kept.max())
            estimated_max = float(edges[m + 1])
            kept_indices = list(range(m + 1))
        else:
            estimated_max = self.L
            kept_indices = []

        n = X.shape[0]
        if n==1:
            if self.use_scaling:
                scaling_factor = 2*math.sqrt(2*math.log(n))   # factor=2,4,8,16-(in worst-case)
                estimated_max = estimated_max / scaling_factor
            else:
                estimated_max = estimated_max
        else:
            estimated_max = estimated_max/math.sqrt(n) + estimated_max * math.sqrt(2) / n

    
        if only_value and not test:
            return estimated_max
        if not test:
            return estimated_max

        return {
            "estimated_max": estimated_max,
            "kept_domain_indices": kept_indices,
            "domain_counts": domain_counts.tolist(),
            "noisy_domain_counts": noisy_domain_counts.tolist(),
            "thresholds": thresholds,
        }


class DPPartitionedMax:
    """
    DP estimator of max l2 norm using geometric bins and Laplace counts.
    """

    def __init__(
        self,
        *,
        L,
        R,
        q = 2.0,
        epsilon = 0.1,
        beta = 0.1,
        use_scaling = True,
    ):
        # Basic checks
        if not (L > 0 and R > L):
            raise ValueError("Require 0 < L < R.")
        if not (q > 1.0):
            raise ValueError("q must be > 1.")
        if not (epsilon > 0):
            raise ValueError("epsilon must be > 0.")
        if not (0 < beta < 1):
            raise ValueError("beta must be in (0, 1).")


        # Public parameters
        self.L = float(L)
        self.R = float(R)
        self.q = float(q)
        self.epsilon = float(epsilon)
        self.beta = float(beta)
        self.use_scaling = use_scaling

        # Privacy for partitioning
        self.eps_part = self.epsilon
        if self.eps_part <= 0.0:
            raise ValueError("resulting epsilon must be > 0; check partition_frac.")

        # Geometric bin edges: [L, L*q, L*q^2, ..., R]
        self.k = int(math.ceil(math.log(self.R / self.L, self.q)))
        edges = [self.L * (self.q ** i) for i in range(self.k)] + [self.R]
        self._edges_cpu = np.array(edges, dtype=np.float64)

        # Noise scale and threshold for counts
        self._lap_scale = 1.0 / self.eps_part
        self._thresh = math.log(self.k / self.beta) / self.eps_part

        # Precompute for log base change
        self._inv_log_q = 1.0 / math.log(self.q)

    def _laplace_noise(self, k):
        return np.random.laplace(loc=0.0, scale=self._lap_scale, size=k)

    def forward(
        self,
        X,
        *,
        test = False,
        only_value = False,   # if True (and test=False) return just the float
        generator=None,
    ):
        if X.ndim != 2:
            raise ValueError("X must be 2D (n, d).")
        edges = self._edges_cpu

        # Map rows to bin ids: floor(log_q(||x||/L))
        norms = np.linalg.norm(X, axis=1)
        ratio = np.clip(norms / edges[0], np.finfo(float).tiny, None)
        domain_ids = np.floor(np.log(ratio) * self._inv_log_q).astype(int)
        domain_ids = np.clip(domain_ids, 0, self.k - 1)

        # Private counts
        domain_counts = np.bincount(domain_ids, minlength=self.k)
        noisy_domain_counts = domain_counts + self._laplace_noise(self.k)
        thresholds = [float(self._thresh)] * int(self.k)

        # Keep bins above threshold
        kept = np.nonzero(noisy_domain_counts >= self._thresh)[0]
        if kept.size > 0:
            m = int(kept.max())
            estimated_max = float(edges[m + 1])
            kept_indices = list(range(m + 1))
        else:
            estimated_max = self.L
            kept_indices = []

        n = X.shape[0]
        if self.use_scaling:
            scaling_factor = math.sqrt(math.log(n))
            #scaling_factor = math.log(n)
            estimated_max = estimated_max / scaling_factor

        if only_value and not test:
            return estimated_max
        if not test:
            return estimated_max

        return {
            "estimated_max": estimated_max,
            "kept_domain_indices": kept_indices,
            "domain_counts": domain_counts.tolist(),
            "noisy_domain_counts": noisy_domain_counts.tolist(),
            "thresholds": thresholds,
        }