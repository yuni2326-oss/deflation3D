"""E38 자료 전 Phase 0 — 반사 쌍 2B(빠른 경로)와 독립 B(계열 망 경로)·반영역 B가 같은 독립점에서 같은 훈련 산술인가.

판정이 아니다. E38을 등록하기 전의 수치 시험이다. 저장된 망을 읽지 않는다(초기 망으로 잰다).

같은 난수 상태에서 `mc_quadrature_paired(2B)`는 `mc_quadrature(B)`와 같은 점 X를 뽑고 [X; RX]를 돌려준다. 정확히 한 계열인
장에서 같은 계열 내적의 피적분함수는 반사에 짝이므로, 이론상 세 구적이 같다:
  - pair-2B(빠른 경로): 점 [X; RX], 가중 V/2B, 일반 망 한 번 평가 + 순서 바꿈(E36 `_train_state`·`_ens_states`의 식)
  - indep-B(계열 망 경로): 점 X, 가중 V/B, 계열 망(`_SectorVecMLP3D`, 점마다 x와 Rx를 평가)
  - half-B: X를 z ≤ h/2 쪽으로 접은 점 X⁺, 가중 V/B, 계열 망
시험 1(단위): 학습 단계의 Rayleigh 몫과 파라미터 기울기, 저장 단계 하나에 대한 정확 사영 뒤의 몫과 기울기.
시험 2(끝에서 끝): `solve_p5_neural`을 몇 회 돌려 두 설정(pair-2B, indep-B)의 이력·파라미터를 비교(단계 1, 그리고 저장
단계 하나 위의 단계 2).
시험 3: 짝 B(E36 설정, B/2 독립점)는 같은 점 X를 쓰지 않는다 — 시험하지 않는다(다른 추정량이다).

실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_phase0_equiv.py > docs/paper4-p5/posthoc/e38_phase0_equiv.txt
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.func import vmap

sys.path.insert(0, os.getcwd())
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = {"device": dev, "torch": torch.__version__}


def rel(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def flat_grads(gs):
    return torch.cat([g.reshape(g.shape[0], -1) for g in gs], 1)


for shape in ("lb05", "lb055h12"):
    base = run.e36_base(shape)
    g = dict(base["geometry"])
    nu, E, rho, h = float(g["nu"]), float(g["E"]), float(g["rho"]), float(g["h"])
    B0 = int(base["mc_points"])                          # 첫 통과의 독립점 수(홀수일 수 있다)
    res = {"B0": B0}
    n_seeds, width, depth = 3, 128, 5

    # ── 시험 1: 단위 ────────────────────────────────────────────────────────────────────────────
    rng_a, rng_b = np.random.default_rng(20261211), np.random.default_rng(20261211)
    X, wX = p5n.mc_quadrature(B0, rng_a, dev, g)                            # indep-B
    P2, w2 = p5n.mc_quadrature(2 * B0, rng_b, dev, g, paired=True)          # pair-2B
    res["pair2B_base_equals_indepB_points"] = bool(torch.equal(P2[:B0], X))
    res["pair2B_mirror_ok"] = bool(torch.equal(P2[B0:], p5n.mirror_points(X, g)))
    res["weights"] = {"indepB": float(wX[0]), "pair2B": float(w2[0]), "V": float(wX.sum())}
    Xh = X.clone()
    up = Xh[:, 2] > 0.5 * h
    Xh[up, 2] = h - Xh[up, 2]                                                 # half-B: 아래 반쪽으로 접는다
    res["half_points_in_lower_half"] = bool((Xh[:, 2] <= 0.5 * h).all())

    refl = torch.tensor(p5n.REFLECT_STATE_SIGN, device=dev)[:, None]
    with torch.random.fork_rng(devices=[]):
        plain_base = p5n._VecMLP3D(width, depth).to(dev).to("meta")
    perm = torch.cat([torch.arange(B0, 2 * B0), torch.arange(0, B0)]).to(dev)
    proj = p5n.PROJECTIONS["exact"]

    for sector in ("minus", "plus"):
        sig = p5n.SECTOR_SIGN[sector]
        trn = p5n.EnsembleVecMLP3D(n_seeds, width, depth, seed=7001, device=dev, sector=sector, zmirror=h)
        sto = p5n.EnsembleVecMLP3D(n_seeds, width, depth, seed=7000, device=dev, sector=sector, zmirror=h)

        def st_sector(ens, pts):
            return vmap(lambda p: p5n._state_one(p, ens.base, pts, None, None, g))(ens.params)

        def st_fast(ens, pts):
            S0 = vmap(lambda p: p5n._state_one(p, plain_base, pts, None, None, g))(ens.params)
            return 0.5 * (S0 + sig * refl * S0[..., perm])

        def rq_all(S, w, prev=None):
            if prev is None:
                return vmap(lambda s_: p5n.rq_from_state(s_, w, nu, E, rho))(S)
            return vmap(lambda s_, q_: p5n.rq_from_state(proj(s_, q_[None], w), w, nu, E, rho))(S, prev)

        out = {}
        params = list(trn.params.values())
        for label, stfn, pts, w in (("indepB", st_sector, X, wX), ("pair2B", st_fast, P2, w2), ("halfB", st_sector, Xh, wX)):
            S = stfn(trn, pts)
            r1 = rq_all(S, w)
            g1 = flat_grads(torch.autograd.grad(r1.sum(), params, retain_graph=True))
            with torch.no_grad():
                Q = stfn(sto, pts)                    # 저장 단계(같은 계열 망)의 원시 상태
            r2 = rq_all(S, w, Q)
            g2 = flat_grads(torch.autograd.grad(r2.sum(), params))
            # 교차 계열 질량 내적(다른 계열의 망 하나와) — 짝 구적에서는 반올림 수준, 독립 구적에서는 표본 잡음
            other = p5n.EnsembleVecMLP3D(n_seeds, width, depth, seed=7002, device=dev,
                                         sector="plus" if sector == "minus" else "minus", zmirror=h)
            with torch.no_grad():
                if label == "pair2B":
                    S0o = vmap(lambda p: p5n._state_one(p, plain_base, pts, None, None, g))(other.params)
                    So = 0.5 * (S0o + (-sig) * refl * S0o[..., perm])
                else:
                    So = st_sector(other, pts)
                cross = torch.einsum("sin,n,sin->s", S[:, :3].detach(), w, So[:, :3])
                nrm = torch.sqrt(torch.einsum("sin,n,sin->s", S[:, :3].detach(), w, S[:, :3].detach())
                                 * torch.einsum("sin,n,sin->s", So[:, :3], w, So[:, :3]))
            out[label] = {"rq": r1.detach(), "grad": g1, "rq_proj": r2.detach(), "grad_proj": g2,
                          "cross_rel": (cross / nrm).abs().max().item()}
        res[sector] = {
            "rq_stage1": out["indepB"]["rq"].cpu().tolist(),
            "rel_rq_pair2B_vs_indepB": rel(out["pair2B"]["rq"], out["indepB"]["rq"]),
            "rel_grad_pair2B_vs_indepB": rel(out["pair2B"]["grad"], out["indepB"]["grad"]),
            "rel_rq_halfB_vs_indepB": rel(out["halfB"]["rq"], out["indepB"]["rq"]),
            "rel_grad_halfB_vs_indepB": rel(out["halfB"]["grad"], out["indepB"]["grad"]),
            "rel_rqproj_pair2B_vs_indepB": rel(out["pair2B"]["rq_proj"], out["indepB"]["rq_proj"]),
            "rel_gradproj_pair2B_vs_indepB": rel(out["pair2B"]["grad_proj"], out["indepB"]["grad_proj"]),
            "rel_rqproj_halfB_vs_indepB": rel(out["halfB"]["rq_proj"], out["indepB"]["rq_proj"]),
            "rel_gradproj_halfB_vs_indepB": rel(out["halfB"]["grad_proj"], out["indepB"]["grad_proj"]),
            "cross_family_mass_cos": {k: out[k]["cross_rel"] for k in out},
        }

    # ── 시험 2: 끝에서 끝(solve_p5_neural 몇 회) ───────────────────────────────────────────────
    common = dict(n_seeds=2, width=width, depth=depth, geometry=g, lr=float(base.get("lr", 2e-3)),
                  resample_every=1, resample_seed=11, audit_grid=tuple(base["audit_grid"]), grid=tuple(base["audit_grid"]),
                  snapshot_every=1, return_params=True, device=dev, sector="minus", seed=3)
    e2e = {}
    t0 = time.perf_counter()
    r_pair = p5n.solve_p5_neural(n_modes=1, iters=6, mc_points=2 * B0, mc_paired=True, **common)
    r_ind = p5n.solve_p5_neural(n_modes=1, iters=6, mc_points=B0, mc_paired=False, **common)
    pk = sorted(r_pair["params"][0])
    e2e["stage1_rel_params"] = max(rel(r_pair["params"][0][k], r_ind["params"][0][k]) for k in pk)
    e2e["stage1_rel_hist"] = rel(np.asarray(r_pair["hist"][0]), np.asarray(r_ind["hist"][0]))
    e2e["stage1_lam_audit"] = {"pair2B": [float(v) for v in r_pair["lam"][:, 0]],
                               "indepB": [float(v) for v in r_ind["lam"][:, 0]]}
    # 단계 2: 저장 단계 하나(같은 계열 망, 위 단계 1의 pair-2B 결과) 위에서
    sto = p5n.EnsembleVecMLP3D(2, width, depth, seed=0, device=dev, sector="minus", zmirror=h)
    for k in sto.params:
        sto.params[k] = torch.as_tensor(r_pair["params"][0][k], device=dev)
    r2_pair = p5n.solve_p5_neural(n_modes=2, iters=6, mc_points=2 * B0, mc_paired=True, stored=[sto], stored_iters=6,
                                  stored_paired=True, **common)
    r2_ind = p5n.solve_p5_neural(n_modes=2, iters=6, mc_points=B0, mc_paired=False, stored=[sto], stored_iters=6,
                                 stored_paired=False, **common)
    e2e["stage2_rel_params"] = max(rel(r2_pair["params"][1][k], r2_ind["params"][1][k]) for k in pk)
    e2e["stage2_rel_hist"] = rel(np.asarray(r2_pair["hist"][1]), np.asarray(r2_ind["hist"][1]))
    e2e["stage2_lam_audit"] = {"pair2B": [float(v) for v in r2_pair["lam"][:, 1]],
                               "indepB": [float(v) for v in r2_ind["lam"][:, 1]]}
    e2e["seconds"] = time.perf_counter() - t0
    res["end_to_end"] = e2e
    OUT[shape] = res
    print(shape, json.dumps(res, ensure_ascii=False, indent=1), flush=True)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "e38_phase0_equiv.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print("done")
