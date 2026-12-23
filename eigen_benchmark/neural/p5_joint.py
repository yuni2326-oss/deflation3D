"""E37 — 3차원 탄성 블록의 공동 부분공간(블록) 신경 고유해석: 망 m개를 함께 학습해 현재 구적의 Rayleigh–Ritz 자취를 줄인다.

순차 풀이(`p5_neural.solve_p5_neural`)의 대조군이다("joint/block neural eigensolver + current-quadrature
orthogonalization + Ritz"). 망·좌표·하드 BC·상태(변위와 기울기 12성분)·에너지 형식은 순차 풀이와 같은 함수를 쓴다.

목적함수는 tr(M⁻¹A)다. M_kl = ∫ρ u_k·u_l, A_kl = a(u_k, u_l)은 현재 훈련 표본에서 잰 행렬이다. 이 값은 스팬 위 Ritz 값의 합이고,
스팬을 바꾸지 않는 선형 변환에 불변이다. 최솟값은 가장 낮은 m개 고유값의 합이고, 그때의 스팬이 가장 낮은 m개 고유공간이다
(자취 최소화, Sameh–Wisniewski 1982). 저장·사영(deflation)이 없고, 모드는 감사 격자에서 Rayleigh–Ritz로 뽑는다.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.func import vmap

from ..problems.p5_block import P5_GEOMETRY
from .p5_neural import EnsembleVecMLP3D, _state_one, input_scale, mc_quadrature, quadrature

JOINT_ARM = "p5_joint_3d[trace minimization]"


def block_forms(S, w, nu: float, E: float = 1.0, rho: float = 1.0):
    """상태 묶음 S:(…, m, 12, n_q)의 질량 행렬 M_kl = ∫ρ u_k·u_l과 강성 행렬 A_kl = a(u_k, u_l).

    A는 `p5_neural.energy_ip`(등방 탄성의 쌍선형 형식)를 모든 짝에 쓴 것과 같다."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    U = S[..., :3, :]
    G = S[..., 3:, :].reshape(*S.shape[:-2], 3, 3, S.shape[-1])
    D = torch.stack([G[..., 0, 0, :], G[..., 1, 1, :], G[..., 2, 2, :]], -2)
    H = torch.stack([G[..., 1, 2, :] + G[..., 2, 1, :], G[..., 0, 2, :] + G[..., 2, 0, :],
                     G[..., 0, 1, :] + G[..., 1, 0, :]], -2)
    tr = D.sum(-2)
    M = rho * torch.einsum("...kin,n,...lin->...kl", U, w, U)
    A = (lam * torch.einsum("...kn,n,...ln->...kl", tr, w, tr)
         + 2.0 * mu * torch.einsum("...kin,n,...lin->...kl", D, w, D)
         + mu * torch.einsum("...kin,n,...lin->...kl", H, w, H))
    return M, A


def ritz(M, A):
    """일반화 고유문제 A x = λ M x(…, m, m) — 오름차순 Ritz 값과 계수 X(열이 Ritz 벡터, Xᵀ M X = I)."""
    L = torch.linalg.cholesky(M)
    eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device).expand_as(M)
    Li = torch.linalg.solve_triangular(L, eye, upper=False)
    C = Li @ A @ Li.mT
    vals, Y = torch.linalg.eigh(0.5 * (C + C.mT))
    return vals, Li.mT @ Y


def trace_objective(M, A, jitter: float = 1e-14):
    """tr(M⁻¹A)(…,). M의 대각 평균에 비례하는 아주 작은 jitter만 더한다(순차 풀이의 정확 사영과 같은 크기)."""
    eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
    jit = jitter * torch.diagonal(M, dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
    return torch.diagonal(torch.linalg.solve(M + jit, A), dim1=-2, dim2=-1).sum(-1)


def solve_p5_joint(n_modes: int = 6, n_seeds: int = 20, iters: int = 20000, seed: int = 0, lr: float = 2e-3,
                   width: int = 128, depth: int = 5, snapshot_every: int = 25, geometry=None,
                   device: str | None = None, audit_grid=None, check_grids=None, mc_points: int | None = None,
                   resample_every: int = 1, resample_seed: int = 0, heartbeat_every: int | None = None,
                   bc: str = "clamped_x0", normalize_input: bool = False, return_params: bool = False,
                   lr_milestones=None) -> dict:
    """망 m개를 함께 학습해 tr(M⁻¹A)를 줄이고, 감사 격자의 Rayleigh–Ritz로 m개 모드를 뽑는다.

    순차 풀이와 짝을 맞춘다: 망 k의 초기화는 순차 풀이 단계 k와 같고(seed × 1000 + k, 0부터), 훈련 표본은 같은 균등 MC를 같은
    난수 씨앗으로 매 `resample_every`회 다시 뽑는다. 학습률·일정·반복 수도 같다(망마다 `iters`회 갱신).
    돌려주는 것: 감사 격자 Ritz 값 `lam`(n_seeds, m), 훈련 표본 Ritz 값 `lam_train`, Ritz 형상 `shapes`(자리마다
    (n_seeds, 3, n_q)), 감사 격자 가중 `w`, 감사 격자 Ritz 값 이력 `hist`(스냅샷, n_seeds, m), 사다리 `lam_ladder`
    (n_seeds, m, 1 + 칸), 학습 초 `seconds`."""
    if not mc_points or not resample_every:
        raise ValueError("공동 부분공간 풀이는 매 반복 다시 뽑는 균등 몬테카를로 구적(mc_points, resample_every)으로만 돈다")
    torch.set_default_dtype(torch.float64)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = P5_GEOMETRY if geometry is None else geometry
    if g.get("kind") == "bilayer":
        raise ValueError("공동 부분공간 풀이는 균질 구조에서만 쓴다")
    nu, E, rho = float(g["nu"]), float(g["E"]), float(g["rho"])
    sc = torch.tensor(input_scale(g), device=dev) if normalize_input else None
    dist = None if bc == "clamped_x0" else bc
    ens = [EnsembleVecMLP3D(n_seeds, width, depth, seed=seed * 1000 + k, device=dev) for k in range(n_modes)]
    opt = torch.optim.Adam([v for e in ens for v in e.params.values()], lr=lr)
    sched = (torch.optim.lr_scheduler.StepLR(opt, step_size=max(iters // 3, 1), gamma=0.4) if lr_milestones is None
             else torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(v) for v in lr_milestones], gamma=0.4))
    pts_a, w_a = quadrature(audit_grid, dev, g)
    rng = np.random.default_rng(resample_seed)

    def states(points):
        """(n_seeds, m, 12, n_q)."""
        return torch.stack([vmap(lambda p, e=e: _state_one(p, e.base, points, sc, dist, g))(e.params)
                            for e in ens], 1)

    def ritz_vals(points, w):
        M, A = block_forms(states(points), w, nu, E, rho)
        return ritz(M, A)[0]

    hist = []
    t0 = time.perf_counter()
    cur_pts = cur_w = None
    for it in range(iters + 1):
        if it % resample_every == 0 and (it < iters or cur_pts is None):
            # 학습하지 않는 실행(iters = 0)도 훈련 표본 Ritz 값을 잴 표본 하나는 뽑는다.
            cur_pts, cur_w = mc_quadrature(mc_points, rng, dev, g)
        if it % snapshot_every == 0 or it == iters:
            with torch.no_grad():
                hist.append(ritz_vals(pts_a, w_a).cpu().numpy().copy())
        if heartbeat_every and it and it % heartbeat_every == 0:
            el = time.perf_counter() - t0
            print(f"[p5 진행] {JOINT_ARM} it={it}/{iters} 경과 {el / 3600:.2f}h ms/iter {el / it * 1000:.1f}", flush=True)
        if it == iters:
            break
        M, A = block_forms(states(cur_pts), cur_w, nu, E, rho)
        opt.zero_grad(set_to_none=True)
        trace_objective(M, A).sum().backward()
        opt.step()
        sched.step()
    secs = time.perf_counter() - t0
    with torch.no_grad():
        S_a = states(pts_a)
        M, A = block_forms(S_a, w_a, nu, E, rho)
        lam, X = ritz(M, A)
        shapes = torch.einsum("skr,skin->srin", X, S_a[:, :, :3])
        lam_train = ritz_vals(cur_pts, cur_w)
        rungs = [ritz_vals(*quadrature(tuple(int(v) for v in gr), dev, g)).cpu().numpy()
                 for gr in (check_grids or [])]
    lam_np = lam.cpu().numpy()
    return {"lam": lam_np, "lam_train": lam_train.cpu().numpy(),
            "shapes": [shapes[:, r].cpu().numpy() for r in range(n_modes)], "w": w_a.cpu().numpy(),
            "hist": np.asarray(hist), "seconds": float(secs), "snapshot_every": int(snapshot_every),
            "lam_ladder": None if not rungs else np.stack([lam_np] + rungs, axis=-1),
            "check_grids": None if not rungs else [tuple(int(v) for v in audit_grid)] + [tuple(int(v) for v in gr)
                                                                                        for gr in check_grids],
            "params": ([{k: v.detach().cpu().numpy() for k, v in e.params.items()} for e in ens]
                       if return_params else None),
            "arm": JOINT_ARM, "n_modes": int(n_modes), "n_seeds": int(n_seeds), "iters": int(iters),
            "mc_points": int(mc_points), "resample_every": int(resample_every), "width": int(width),
            "depth": int(depth), "lr": float(lr), "normalize_input": bool(normalize_input), "bc": bc,
            "disclosure": {**ens[0].disclosure(), "n_networks_per_seed": int(n_modes),
                           "objective": "trace of the current-quadrature Rayleigh-Ritz pencil, tr(M^-1 A), with "
                                        "all networks of a seed trained jointly; modes are the Ritz vectors on the "
                                        "audit grid; no stored stages and no projection"}}
