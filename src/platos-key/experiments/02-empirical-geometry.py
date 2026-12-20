#!/usr/bin/env python3
"""PK2: Multi-seed compositional representation geometry, GL(d) shear controls, and causal interventions.

Trains 10 independent neural networks (NumPy + SciPy) on a 3-factor compositional task
(4 colors x 4 shapes x 4 sizes = 64 items) with an 8-dimensional bottleneck representation.
Tests:
  2A. Cross-seed alignment: raw cosine vs. Orthogonal Procrustes vs. Linear CKA vs. GL(d) R^2.
  2B. Shear-reparameterization control: exact behavior preservation under A in GL(8),
      showing Linear CKA & Procrustes degrade while GL(8) R^2 and parallelogram analogies stay invariant.
  2C. Causal steering interventions on factor 0 (color: 0 -> 1):
      naive difference vector vs. dual-nullspace-projected causal vector (ker(W_shape) cap ker(W_size))
      vs. norm-matched random-direction controls, both before and after shear.
"""

import numpy as np
from scipy.linalg import orthogonal_procrustes, null_space


def make_dataset():
    """64 items with 3 independent 4-way factors; 12-dim concatenated one-hot inputs."""
    items = [(c, s, z) for c in range(4) for s in range(4) for z in range(4)]
    X = np.zeros((64, 12), dtype=np.float64)
    y_c = np.zeros(64, dtype=int)
    y_s = np.zeros(64, dtype=int)
    y_z = np.zeros(64, dtype=int)
    for i, (c, s, z) in enumerate(items):
        X[i, c] = 1.0
        X[i, 4 + s] = 1.0
        X[i, 8 + z] = 1.0
        y_c[i], y_s[i], y_z[i] = c, s, z
    return X, (y_c, y_s, y_z), items


def softmax(Z):
    Zm = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Zm)
    return E / E.sum(axis=1, keepdims=True)


def train_model(X, ys, seed: int, d: int = 8, steps: int = 1200, lr: float = 0.4, wd: float = 1e-4):
    """Train a 2-layer tanh-bottleneck multi-head classifier from an independent random seed."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.4, size=(X.shape[1], d))
    b1 = np.zeros(d)
    Ws = [rng.normal(0, 0.4, size=(d, 4)) for _ in range(3)]
    bs = [np.zeros(4) for _ in range(3)]

    N = X.shape[0]
    for _ in range(steps):
        pre = X @ W1 + b1
        H = np.tanh(pre)
        dH = np.zeros_like(H)
        for head in range(3):
            logits = H @ Ws[head] + bs[head]
            probs = softmax(logits)
            dlogits = probs.copy()
            dlogits[np.arange(N), ys[head]] -= 1.0
            dlogits /= N
            dW = H.T @ dlogits + wd * Ws[head]
            db = dlogits.sum(axis=0)
            dH += dlogits @ Ws[head].T
            Ws[head] -= lr * dW
            bs[head] -= lr * db
        dpre = dH * (1.0 - H ** 2)
        W1 -= lr * (X.T @ dpre + wd * W1)
        b1 -= lr * dpre.sum(axis=0)

    H = np.tanh(X @ W1 + b1)
    accs = [float(np.mean(np.argmax(H @ Ws[h] + bs[h], axis=1) == ys[h])) for h in range(3)]
    return {"H": H, "Ws": Ws, "bs": bs, "accs": accs}


def linear_cka(A, B):
    A0 = A - A.mean(axis=0, keepdims=True)
    B0 = B - B.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(A0.T @ B0, "fro") ** 2
    na = np.linalg.norm(A0.T @ A0, "fro")
    nb = np.linalg.norm(B0.T @ B0, "fro")
    return float(hsic / (na * nb))


def procrustes_r2(A, B):
    A0 = A - A.mean(axis=0, keepdims=True)
    B0 = B - B.mean(axis=0, keepdims=True)
    R, _ = orthogonal_procrustes(A0, B0)
    pred = A0 @ R
    return float(1.0 - np.sum((B0 - pred) ** 2) / np.sum(B0 ** 2))


def gl_regression_r2(A, B):
    A0 = A - A.mean(axis=0, keepdims=True)
    B0 = B - B.mean(axis=0, keepdims=True)
    M, _, _, _ = np.linalg.lstsq(A0, B0, rcond=None)
    pred = A0 @ M
    return float(1.0 - np.sum((B0 - pred) ** 2) / np.sum(B0 ** 2))


def raw_cosine(A, B):
    num = np.sum(A * B, axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12
    return float(np.mean(num / den))


def parallelogram_error(H, items):
    """Mean relative error of color-shift analogies: (h(1,s,z) - h(0,s,z)) vs mean color-shift."""
    idx = {item: i for i, item in enumerate(items)}
    diffs = np.array([H[idx[(1, s, z)]] - H[idx[(0, s, z)]] for s in range(4) for z in range(4)])
    mean_diff = diffs.mean(axis=0, keepdims=True)
    return float(np.linalg.norm(diffs - mean_diff, "fro") / (np.linalg.norm(diffs, "fro") + 1e-12))


def evaluate_steering(H, Ws, bs, ys, v, alpha=1.0):
    """Apply h -> h + alpha * v to all color=0 items; measure color=0->1 flip rate and off-target logit shift."""
    mask = (ys[0] == 0)
    H_sub = H[mask]
    H_steered = H_sub + alpha * v[None, :]
    # Target: fraction of color=0 items whose predicted color becomes 1
    pred_c_after = np.argmax(H_steered @ Ws[0] + bs[0], axis=1)
    flip_rate = float(np.mean(pred_c_after == 1))
    # Off-target: max absolute logit change on shape (head 1) and size (head 2)
    d_shape = np.max(np.abs((H_steered @ Ws[1]) - (H_sub @ Ws[1])))
    d_size = np.max(np.abs((H_steered @ Ws[2]) - (H_sub @ Ws[2])))
    # Off-target accuracy retention
    acc_shape = float(np.mean(np.argmax(H_steered @ Ws[1] + bs[1], axis=1) == ys[1][mask]))
    acc_size = float(np.mean(np.argmax(H_steered @ Ws[2] + bs[2], axis=1) == ys[2][mask]))
    return flip_rate, float(max(d_shape, d_size)), min(acc_shape, acc_size)


def dual_nullspace_direction(H, Ws, ys):
    """Project naive color(0->1) direction into ker(W_shape^T) cap ker(W_size^T) (zero off-target logit shift)."""
    v_naive = H[ys[0] == 1].mean(axis=0) - H[ys[0] == 0].mean(axis=0)
    # Off-target readout constraints: v @ W_s = 0 and v @ W_z = 0 (actually differences of columns suffice,
    # and full nullspace of [W_s, W_z]^T guarantees exact 0 logit shift on every shape and size class).
    # Note: W_s has 4 columns, W_z has 4 columns, but their columns span at most a 6-dim subspace of R^8
    # (or we constrain column differences W[:, c] - W[:, 0], which is 3 + 3 = 6 constraints in R^8, leaving >= 2D!).
    C_s = (Ws[1][:, 1:] - Ws[1][:, :1]).T  # (3, d)
    C_z = (Ws[2][:, 1:] - Ws[2][:, :1]).T  # (3, d)
    C = np.vstack([C_s, C_z])              # (6, d)
    N_basis = null_space(C)                # (d, >=2)
    # Project v_naive onto N_basis and scale to match target logit effect on (color 1 - color 0)
    v_proj = N_basis @ (N_basis.T @ v_naive)
    # Normalize target logit shift (v · (u_1 - u_0)) to match v_naive's target logit shift
    u_diff = Ws[0][:, 1] - Ws[0][:, 0]
    scale = float((v_naive @ u_diff) / (v_proj @ u_diff + 1e-12))
    return v_naive, scale * v_proj


def main():
    X, ys, items = make_dataset()
    models = [train_model(X, ys, seed=100 + s) for s in range(10)]
    min_acc = min(min(m["accs"]) for m in models)
    print(f"Trained 10 independent seeds (d=8 bottleneck); min accuracy across all heads = {min_acc:.4f}")
    assert min_acc == 1.0

    # 2A. Cross-seed alignment across all 45 pairs
    raw_cos, proc_r2, ckas, gl_r2s = [], [], [], []
    for i in range(10):
        for j in range(i + 1, 10):
            Hi, Hj = models[i]["H"], models[j]["H"]
            raw_cos.append(raw_cosine(Hi, Hj))
            proc_r2.append(procrustes_r2(Hi, Hj))
            ckas.append(linear_cka(Hi, Hj))
            gl_r2s.append(gl_regression_r2(Hi, Hj))
    print("\n2A. Cross-seed geometric alignment (45 seed pairs, mean +/- std):")
    print(f"  Raw cosine (unaligned):  {np.mean(raw_cos):+.4f} +/- {np.std(raw_cos):.4f}")
    print(f"  Orthogonal Procrustes:   {np.mean(proc_r2):+.4f} +/- {np.std(proc_r2):.4f}")
    print(f"  Linear CKA:              {np.mean(ckas):+.4f} +/- {np.std(ckas):.4f}")
    print(f"  GL(8) linear R^2:        {np.mean(gl_r2s):+.4f} +/- {np.std(gl_r2s):.4f}")

    # 2B. Behavior-preserving GL(8) shear control on seed 0
    m0 = models[0]
    rng = np.random.default_rng(7)
    A = np.eye(8) + 2.5 * np.triu(rng.normal(0, 1, size=(8, 8)), k=1)  # upper-triangular shear, det=1
    A_inv = np.linalg.inv(A)
    H_shear = m0["H"] @ A.T
    Ws_shear = [A_inv.T @ W for W in m0["Ws"]]
    max_logit_diff = max(
        float(np.max(np.abs((H_shear @ Ws_shear[h] + m0["bs"][h]) - (m0["H"] @ m0["Ws"][h] + m0["bs"][h]))))
        for h in range(3)
    )
    print("\n2B. Behavior-preserving GL(8) shear control (seed 0 vs. sheared seed 0):")
    print(f"  Max logit change across all 64x12 outputs: {max_logit_diff:.2e}")
    print(f"  Linear CKA (degrades under shear):         {linear_cka(m0['H'], H_shear):.4f}")
    print(f"  Orthogonal Procrustes R^2 (degrades):      {procrustes_r2(m0['H'], H_shear):.4f}")
    print(f"  GL(8) linear R^2 (exact invariant):        {gl_regression_r2(m0['H'], H_shear):.6f}")
    print(f"  Parallelogram error before / after shear:  {parallelogram_error(m0['H'], items):.4f} / {parallelogram_error(H_shear, items):.4f}")

    # 2C. Causal steering interventions (original vs. sheared coordinates)
    print("\n2C. Causal steering (color 0 -> 1) on seed 0 (original vs. sheared):")
    for label, H_cur, Ws_cur in [("Original", m0["H"], m0["Ws"]), ("Sheared", H_shear, Ws_shear)]:
        v_naive, v_causal = dual_nullspace_direction(H_cur, Ws_cur, ys)
        fl_n, side_n, acc_n = evaluate_steering(H_cur, Ws_cur, m0["bs"], ys, v_naive)
        fl_c, side_c, acc_c = evaluate_steering(H_cur, Ws_cur, m0["bs"], ys, v_causal)
        # Random-direction control (20 norm-matched random vectors)
        fl_rs, side_rs, acc_rs = [], [], []
        v_norm = np.linalg.norm(v_causal)
        for r in range(20):
            vr = rng.normal(0, 1, size=8)
            vr = vr * (v_norm / np.linalg.norm(vr))
            fl_r, side_r, acc_r = evaluate_steering(H_cur, Ws_cur, m0["bs"], ys, vr)
            fl_rs.append(fl_r); side_rs.append(side_r); acc_rs.append(acc_r)
        # Note: side_c measures max logit shift; check logit-difference shift on shape & size
        C_s = (Ws_cur[1][:, 1:] - Ws_cur[1][:, :1]).T
        C_z = (Ws_cur[2][:, 1:] - Ws_cur[2][:, :1]).T
        max_diff_side_c = float(np.max(np.abs(np.vstack([C_s, C_z]) @ v_causal)))
        max_diff_side_n = float(np.max(np.abs(np.vstack([C_s, C_z]) @ v_naive)))
        print(f"  [{label}]")
        print(f"    Naive diff vector:       flip={fl_n:.3f}, off-target logit-diff shift={max_diff_side_n:.4f}, off-target acc={acc_n:.3f}")
        print(f"    Dual-nullspace causal:   flip={fl_c:.3f}, off-target logit-diff shift={max_diff_side_c:.2e}, off-target acc={acc_c:.3f}")
        print(f"    Random-direction (x20):  flip={np.mean(fl_rs):.3f}, off-target max logit shift={np.mean(side_rs):.4f}, off-target acc={np.mean(acc_rs):.3f}")


if __name__ == "__main__":
    main()
