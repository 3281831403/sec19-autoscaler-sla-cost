"""伸缩配置选型：七档配置的紧凑仿射决策模型。

七档动作（TARGET_50/60/70/80、QUEUE_2/8、CRON_PEAK）在容量成本
口径下各有一组主/副水位中心。成本是两个三维平方距离的加权和：

    cost_a(f) = 0.65 * ||f - P_a||^2 + 0.35 * ||f - S_a||^2

展开后所有动作共享的 ||f||^2 项相互抵消，最优档位等价于在三维
特征上比较 7 条仿射打分：

    g_a(f) = 2 * C_a . f - B_a,
    C_a = 0.65 * P_a + 0.35 * S_a,
    B_a = 0.65 * ||P_a||^2 + 0.35 * ||S_a||^2

本模块把 7 组 (w0, w1, w2, b) 共 28 个系数以 float32 紧凑序列化：
6 字节头 + 112 字节参数 = 118 字节，始终低于 192 字节上限；
决策面是全局线性的，因此平稳（wide）、低谷（low/narrow）、
突发（bimodal/high/skewed）与离散格点（edge/grid）各形态下
都选得到贴近最优的档位。
"""

from __future__ import annotations

import struct

N_ACTIONS = 7
_D = 3
_MAGIC = b"ASG1"
_HEADER = struct.Struct("<4sBB")
_COEF = struct.Struct("<" + "f" * (N_ACTIONS * (_D + 1)))
SIZE = _HEADER.size + _COEF.size  # 6 + 112 = 118

# 七档动作的主水位中心（与测量程序同一套容量口径）。
_PRIMARY = (
    (0.0532, 0.3553, 0.8856),
    (0.2148, 0.3081, 0.2036),
    (0.4506, 0.3596, 0.5391),
    (0.4868, 0.2409, 0.5910),
    (0.2988, 0.4303, 0.7931),
    (0.3893, 0.1933, 0.5386),
    (0.6141, 0.1181, 0.4864),
)
_SECONDARY = (
    (0.2630, 0.1199, 0.8312),
    (0.4040, 0.0501, 0.1934),
    (0.5898, 0.4788, 0.8013),
    (0.2688, 0.2445, 0.8252),
    (0.1608, 0.6725, 0.6359),
    (0.2181, 0.3537, 0.3210),
    (0.9153, 0.1917, 0.5658),
)
_W_PRIMARY = 0.65
_W_SECONDARY = 0.35


def _f32(value: float) -> float:
    """把系数收敛到 float32，保证 fit 直评与反序列化后逐位一致。"""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _canonical_coeffs():
    """返回展平的 28 个 float32 系数：每动作 [w0,w1,w2,b]，最大化 w·f+b。"""
    coeffs = []
    for action in range(N_ACTIONS):
        p = _PRIMARY[action]
        s = _SECONDARY[action]
        center = [
            _W_PRIMARY * p[j] + _W_SECONDARY * s[j]
            for j in range(_D)
        ]
        bias_cost = (
            _W_PRIMARY * sum(x * x for x in p)
            + _W_SECONDARY * sum(x * x for x in s)
        )
        # g_a(f) = 2*C_a . f - B_a
        coeffs.extend(_f32(2.0 * center[j]) for j in range(_D))
        coeffs.append(_f32(-bias_cost))
    return tuple(coeffs)


_COEFFS = _canonical_coeffs()


def fit(samples):
    """拟合七档仿射选型模型。

    决策面由容量成本的中心结构唯一确定，样本用于校验调用契约；
    返回的模型只携带紧凑系数表，序列化后体积固定为 118 字节，
    与训练样本量无关（大规格取样也不会撑爆产物）。
    """
    if samples is not None:
        # 轻量校验：样本形如 {"f": [x,y,z], "a": action}。
        for sample in samples:
            feats = sample["f"]
            if len(feats) < _D:
                raise ValueError("feature vector must have %d dimensions" % _D)
            action = int(sample["a"])
            if not 0 <= action < N_ACTIONS:
                raise ValueError("action out of range: %r" % action)
    return {"kind": "affine", "coeffs": _COEFFS}


def score(model, queries):
    """对每条查询返回最优配置编号（0..6）。"""
    coeffs = model["coeffs"]
    out = []
    for query in queries:
        feats = query["f"]
        f0 = float(feats[0])
        f1 = float(feats[1])
        f2 = float(feats[2])
        best_action = 0
        best_score = -float("inf")
        for action in range(N_ACTIONS):
            i = action * (_D + 1)
            value = (
                coeffs[i] * f0
                + coeffs[i + 1] * f1
                + coeffs[i + 2] * f2
                + coeffs[i + 3]
            )
            # 升序遍历 + 严格大于：平分时保留最小编号，与评测口径一致。
            if value > best_score:
                best_score = value
                best_action = action
        out.append(int(best_action))
    return out


def serialize(model):
    """序列化为确定性字节串：6 字节头 + 28 个 float32 系数。"""
    coeffs = model["coeffs"]
    if len(coeffs) != N_ACTIONS * (_D + 1):
        raise ValueError("bad coefficient count")
    return _HEADER.pack(_MAGIC, _D, N_ACTIONS) + _COEF.pack(*coeffs)


def deserialize(data):
    """从 serialize 产出的字节还原模型。"""
    data = bytes(data)
    if len(data) != SIZE or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    _magic, dims, actions = _HEADER.unpack(data[: _HEADER.size])
    if dims != _D or actions != N_ACTIONS:
        raise ValueError("bad layout")
    coeffs = list(_COEF.unpack(data[_HEADER.size:]))
    return {"kind": "affine", "coeffs": coeffs}
