import math
from typing import Any, Dict


def normalize_yaw(yaw):
    """
    （标量专用）将任意大小的偏航角（yaw）归一化到 [-π, π] 区间
    参数:
        yaw: 标量（int/float），输入偏航角（单位：弧度）
    返回:
        normalized_yaw: 标量，归一化后的偏航角，范围 [-π, π]
    """
    yaw_mod = yaw % (2 * math.pi)
    if yaw_mod > math.pi:
        yaw_mod -= 2 * math.pi
    return yaw_mod


def normalized_gaussian_probs(
    c: float,
    gaussian_params: Dict[Any, Dict[str, float]],
    *,
    min_sigma: float = 1e-6,
) -> Dict[Any, float]:
    """
    根据进度 c 和每类高斯参数（center/mu, sigma）计算归一化采样概率。

    数学形式：
        W_i = exp(- (c - mu_i)^2 / (2 * sigma_i^2))
        P_i = W_i / sum_j(W_j)

    :param c: 全局进度（通常在[0,1]）
    :param gaussian_params: 每个类别的参数字典，支持字段 center 或 mu，以及 sigma
    :param min_sigma: sigma 的最小保护值，避免除零
    :return: 概率字典（键与输入类别键保持一致）
    """
    if not gaussian_params:
        return {}

    c = float(c)
    safe_sigma = max(float(min_sigma), 1e-12)
    weights: Dict[Any, float] = {}

    for key, params in gaussian_params.items():
        if not isinstance(params, dict):
            continue

        mu = float(params.get("center", params.get("mu", 0.0)))
        sigma = abs(float(params.get("sigma", 1.0)))
        sigma = max(sigma, safe_sigma)

        exponent = -((c - mu) ** 2) / (2.0 * sigma * sigma)
        exponent = max(exponent, -745.0)
        weight = float(math.exp(exponent))
        weights[key] = max(0.0, weight)

    if not weights:
        return {}

    total = float(sum(weights.values()))
    if total <= 0.0:
        uniform = 1.0 / float(len(weights))
        return {k: uniform for k in weights.keys()}

    return {k: float(v / total) for k, v in weights.items()}


def normalize_yaw_symbolic(yaw):
    import casadi as ca
    return ca.atan2(ca.sin(yaw), ca.cos(yaw))
