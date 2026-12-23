"""E38 등록 전의 진단(학습 없음) — E36·E37의 저장된 망(`p5_params_*.npz`)으로 잰다. 망은 공개하지 않으므로 출력을 함께 둔다. 판정이 아니다.

A. 고정 출력의 훈련 몫 분산: E36 SF 망(m1, m2, p1)에서 반복마다 새로 뽑는 훈련 구적의 Rayleigh 몫을 여러 번 잰다.
   짝 B(E36, 독립점 B/2), 독립 B/2, 독립 B0(첫 통과·PS와 같은 독립점 수 = 짝 2B0)의 분산·평균을 비교한다.
B. 계열별 Rayleigh–Ritz(계획서 §8.1): SF의 minus 4개·plus 3개 망의 스팬에서 계열마다 Ritz를 풀고(감사 격자),
   Ritz 값으로 두 계열을 합쳐 앞 6개를 낸다. 사다리는 Ritz 계수를 고정하고 잰다. 채점은 E36 자리 채점과 같은 기준
   (FEM 모드 i와 MAC ≥ 0.9, e_λ ≤ 0.05, 꼬리 폭 ≤ 10⁻³). 같은 채점으로 원래 SF 병합도 기록에서 다시 센다.
C. PS(+1) 스팬의 Rayleigh–Ritz(새 형상 셋, 단계 1–7): 기존 B2 도구(`p5_exploit.rr_rows`) 그대로. 정렬(+1) 판독도 같이 나온다.
D. 스팬 MAC(계획서 §8.3): E37 공동 학습 망 6개, PS 단계 1–6·1–7의 스팬이 FEM 모드 k를 얼마나 담는가 bᵀM⁺b/(φ,φ).
E. 학습 반복 시간: 짝 B(E36)와 짝 2B0(E38 후보)의 ms/반복, 계열 단계 1과 4(저장 단계 3개).

실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_prep_diag.py A B C D > docs/paper4-p5/posthoc/e38_prep_diag.txt
(E는 반복 시간을 재므로 값이 장비에 달려 있다.)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402
from eigen_benchmark.drivers import p5_exploit as ex, p5_stats as st, run_p5_neural as run  # noqa: E402
from eigen_benchmark.drivers import run_p5_joint as rj  # noqa: E402

torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = "docs/_generated/data/paper4"
SHAPES = ("lb04", "lb05", "lb045", "lb055h12", "lb060h12")
NEW = ("lb045", "lb055h12", "lb060h12")
PARTS = set(sys.argv[1:]) or {"A", "B", "C", "D", "E"}
CHUNK = 50000
RES = {}


def nseeds(s):
    return run.E36_SEEDS[s] or 20


def pct(x):
    return f"{100 * x:.2f}%"


def lamref_of(kw):
    return {int(k): float(v["lam_star"]) for k, v in run._reference(D, kw["ref_name"]).items()}


_FEM = {}


def ref_shapes(kw):
    """grid_v2가 `mac_ref`에 쓰는 것과 같은 참조 모드형상(감사 격자의 점)."""
    g = dict(kw["geometry"])
    key = (json.dumps(g, sort_keys=True), tuple(kw["audit_grid"]))
    if key not in _FEM:
        n_ref = max(lamref_of(kw))
        _FEM[key] = run._reference_shapes(n_ref, tuple(kw["audit_grid"]), g, kw.get("bc", "clamped_x0"),
                                          start_vector="ones" if kw.get("pair_scoring") else None,
                                          level=kw.get("ref_level"))
    return _FEM[key]


def rq_batch(F, w, g):
    nu, rho, E = float(g["nu"]), float(g["rho"]), float(g["E"])
    return torch.vmap(torch.vmap(lambda f_: p5n.rq_from_state(f_, w, nu, E, rho)))(F)


def family_nets(s, c, depth):
    h = float(run.e36_base(s)["geometry"]["h"])
    tag = run.e36_tag(s, c, depth)
    return ex.load_ensembles(f"{D}/p5_params_{tag}.npz", "exact", "mc", depth, nseeds(s), 128, 5, dev,
                             sector=c, zmirror=h)


def rec_by_seed(tag, mode):
    return {int(r["seed"]): r for r in st.load(D, tag) if int(r["mode"]) == int(mode)}


# ── A. 고정 출력의 훈련 몫 분산 ────────────────────────────────────────────────────────────────
if "A" in PARTS:
    print("# A. 고정 출력의 훈련 몫(Rayleigh) 분산 — E36 SF 망, 반복마다 새 표본", flush=True)
    R = 64
    outA = {}
    for s in ("lb05", "lb055h12", "lb04"):
        base = run.e36_base(s)
        g = dict(base["geometry"])
        B0 = int(base["mc_points"])
        Be = B0 + B0 % 2
        lam = lamref_of(base)
        mnets = family_nets(s, "minus", 2)
        pnet = family_nets(s, "plus", 1)[0]
        nets = {"m1": mnets[0], "m2": mnets[1], "p1": pnet}
        pos = {"m1": 1, "p1": 2, "m2": 3}               # E36의 70/70 계열 순서 -+-+-- 에서의 자리
        audit = {"m1": rec_by_seed(run.e36_tag(s, "minus", 1), 1), "m2": rec_by_seed(run.e36_tag(s, "minus", 2), 2),
                 "p1": rec_by_seed(run.e36_tag(s, "plus", 1), 1)}
        ests = {"pairB": (Be, True), "indepBhalf": (Be // 2, False), "indepB0": (B0, False)}
        vals = {e: {q: [] for q in nets} for e in ests}
        for ei, (e, (n, paired)) in enumerate(ests.items()):
            rng = np.random.default_rng(20261211 + 17 * ei)
            for _ in range(R):
                P, w = p5n.mc_quadrature(n, rng, dev, g, paired=paired)
                with torch.no_grad():
                    S = {q: p5n.state_batch(nets[q], P, None, None, g) for q in nets}
                    nu, rho, E = float(g["nu"]), float(g["rho"]), float(g["E"])
                    rq = lambda X: torch.vmap(lambda x_: p5n.rq_from_state(x_, w, nu, E, rho))(X)
                    vals[e]["m1"].append(rq(S["m1"]).cpu().numpy())
                    vals[e]["p1"].append(rq(S["p1"]).cpu().numpy())
                    proj = p5n.PROJECTIONS["exact"]
                    Sp = torch.vmap(lambda a, b: proj(a, b[None], w))(S["m2"], S["m1"])
                    vals[e]["m2"].append(rq(Sp).cpu().numpy())
        res = {"B0": B0, "Be": Be, "R": R}
        print(f"\n## {s}: B0 = {B0}(첫 통과·PS 독립점), 짝 B = {Be}(독립점 {Be // 2}), 시드 {nseeds(s)}, 추첨 {R}회")
        for q in ("m1", "p1", "m2"):
            lam_q = lam[pos[q]]
            lam_aud = np.array([audit[q][k]["Lam"] for k in range(nseeds(s))])
            row = {}
            for e in ests:
                V = np.asarray(vals[e][q])                     # (R, n_seeds)
                row[e] = {"rel_std_med": float(np.median(V.std(0, ddof=1) / lam_q)),
                          "rel_bias_med": float(np.median((V.mean(0) - lam_aud) / lam_q)),
                          "var": V.var(0, ddof=1)}
            ratio = row["pairB"]["var"] / row["indepB0"]["var"]
            ratio_h = row["pairB"]["var"] / row["indepBhalf"]["var"]
            e_aud = (lam_aud - lam_q) / lam_q
            res[q] = {"position": pos[q], "lam_ref": lam_q,
                      **{e: {k: v for k, v in row[e].items() if k != "var"} for e in ests},
                      "var_ratio_pairB_over_indepB0_median": float(np.median(ratio)),
                      "var_ratio_pairB_over_indepB0_range": [float(ratio.min()), float(ratio.max())],
                      "var_ratio_pairB_over_indepBhalf_median": float(np.median(ratio_h)),
                      "e_lam_audit_median": float(np.median(e_aud))}
            print(f"- {q}(자리 {pos[q]}, λ* {lam_q:.5g}): 훈련 몫의 표준편차/λ* 중앙 — 짝 B {pct(row['pairB']['rel_std_med'])}, "
                  f"독립 B/2 {pct(row['indepBhalf']['rel_std_med'])}, 독립 B0 {pct(row['indepB0']['rel_std_med'])}; "
                  f"분산비 짝B/독립B0 중앙 {np.median(ratio):.2f}(범위 {ratio.min():.2f}–{ratio.max():.2f}), "
                  f"짝B/독립B/2 {np.median(ratio_h):.2f}; (평균 − 감사 Λ)/λ* 중앙 짝 B {pct(row['pairB']['rel_bias_med'])}, "
                  f"독립 B0 {pct(row['indepB0']['rel_bias_med'])}; 이 망의 감사 e_λ 중앙 {pct(np.median(e_aud))}", flush=True)
        outA[s] = res
    RES["A"] = outA


# ── B. 계열별 Rayleigh–Ritz와 병합 ────────────────────────────────────────────────────────────
def ritz_family(fns, kw, g, rungs):
    """계열 스팬의 Ritz: μ, Ritz 함수의 감사 격자 변위, 사다리 Λ(계수 고정), 순차 재구성 Λ, 회전·조건수."""
    nu, rho = float(g["nu"]), float(g["rho"])
    Pa, Wa = p5n.quadrature(tuple(kw["audit_grid"]), dev, g)
    Ea = p5n.young_at(Pa, g)
    with torch.no_grad():
        S = torch.stack([f(Pa) for f in fns], 1)
        K, M = ex.rr_matrices(S, Wa, nu, Ea, rho)
    del S
    n_s, m = K.shape[0], K.shape[1]
    sol = [ex.rr_solve(K[i].cpu().numpy(), M[i].cpu().numpy()) for i in range(n_s)]
    if any(o["Z"].shape[1] != m for o in sol):
        raise RuntimeError("Ritz 방향이 줄었다(질량 그람 계수 부족)")
    Z = torch.as_tensor(np.stack([o["Z"] for o in sol]), device=dev)
    mu = np.stack([o["mu"] for o in sol])
    with torch.no_grad():
        Fa = ex._rr_combine(fns, Z, Pa)
        mu_chk = rq_batch(Fa, Wa, g).cpu().numpy()
        phi = Fa[:, :, :3].cpu().numpy()
        del Fa
        lad = [mu_chk]
        for gg in rungs:
            Pg, Wg = p5n.quadrature(tuple(gg), dev, g)
            Fg = ex._rr_combine(fns, Z, Pg)
            lad.append(rq_batch(Fg, Wg, g).cpu().numpy())
            del Fg
            torch.cuda.empty_cache()
    lad = np.stack(lad, -1)                                         # (n_s, m, 1 + 칸)
    return {"mu": mu, "mu_chk": mu_chk, "phi": phi, "lad": lad, "w": Wa.cpu().numpy(),
            "lam_seq": np.stack([o["lam_seq"] for o in sol]) if all(o["lam_seq"] is not None for o in sol) else None,
            "rotation": np.array([[1.0 - np.max(np.abs(o["C"][i])) for i in range(m)] for o in sol])
            if all(o["C"] is not None for o in sol) else None,
            "cond": np.array([o["cond"] for o in sol])}


def score_cells(cands, lamref, m=6, mac_min=0.9, elam_max=0.05, tol=1e-3):
    """cands: 시드 → [(값, 계열, 계열 안 순위, MAC 목록, 꼬리 폭)] — 값 오름차순으로 앞 m개를 자리 1..m에 채점."""
    out = {}
    for s_, cs in cands.items():
        cs = sorted(cs, key=lambda t: (t[0], 0 if t[1] == "minus" else 1, t[2]))[:m]
        cells = []
        for i, (val, c, j, macs, tail) in enumerate(cs):
            e = abs(val - lamref[i + 1]) / lamref[i + 1]
            mac = float(macs[i])
            acc = mac >= mac_min and e <= elam_max
            stab = bool(np.isfinite(tail) and tail <= tol)
            cells.append({"pos": i + 1, "fam": c, "rank": j, "val": float(val), "e": float(e), "mac": mac,
                          "best": int(np.nanargmax(macs)) + 1, "tail": float(tail), "acc": bool(acc), "ok": bool(acc and stab)})
        out[s_] = cells
    return out


def summarize(sc, m=6):
    seeds = sorted(sc)
    return {"complete": int(sum(all(c["ok"] for c in sc[s_]) for s_ in seeds)), "n": len(seeds),
            "ok_by_pos": [int(sum(sc[s_][i]["ok"] for s_ in seeds)) for i in range(m)],
            "e_med_by_pos": [float(np.median([sc[s_][i]["e"] for s_ in seeds])) for i in range(m)],
            "e_max_by_pos": [float(np.max([sc[s_][i]["e"] for s_ in seeds])) for i in range(m)],
            "fam_seq": sorted({"".join("-" if c["fam"] == "minus" else "+" for c in sc[s_]) for s_ in seeds}),
            "wrong_mode": int(sum(c["best"] != c["pos"] for s_ in seeds for c in sc[s_]))}


if "B" in PARTS:
    print("\n# B. 계열별 Rayleigh–Ritz(SF 후보 7개 = minus 4 + plus 3, 감사 격자) — 원래 병합과 같은 채점", flush=True)
    outB = {}
    for s in SHAPES:
        t0 = time.perf_counter()
        kw = run.e36_settings(s, "minus", 1, data_dir=D)
        g = dict(kw["geometry"])
        lam = lamref_of(kw)
        shapes = ref_shapes(kw)
        rungs = [tuple(r) for r in kw["check_grids"]]
        ns = nseeds(s)
        orig, ritz, recon, rot, cond = {k: [] for k in range(ns)}, {k: [] for k in range(ns)}, [], [], []
        for c, depth in (("minus", 4), ("plus", 3)):
            nets = family_nets(s, c, depth)
            fns = [ex._state_fn(e, None, None, g, CHUNK) for e in nets]
            o = ritz_family(fns, kw, g, rungs)
            recs_last = {int(r["seed"]): r for r in st.load(D, run.e36_tag(s, c, depth))}
            recs = [rec_by_seed(run.e36_tag(s, c, j), j) for j in range(1, depth + 1)]
            if o["lam_seq"] is not None:
                ref_lam = np.array([[recs[j][k]["Lam"] for j in range(depth)] for k in range(ns)])
                recon.append(float(np.max(np.abs(o["lam_seq"] - ref_lam) / np.abs(ref_lam))))
            if o["rotation"] is not None:
                rot.append(float(o["rotation"].max()))
            cond.append(float(o["cond"].max()))
            recon.append(float(np.max(np.abs(o["mu_chk"] - o["mu"]) / np.abs(o["mu"]))))
            for k in range(ns):
                for j in range(depth):
                    r = recs[j][k]
                    orig[k].append((float(r["Lam"]), c, j + 1, list(r["mac_ref"]), float(r["ladder_tail_spread"])))
                    macs = [run._mass_mac(o["phi"][k, j], R_, o["w"]) for R_ in shapes]
                    ritz[k].append((float(o["mu"][k, j]), c, j + 1, macs,
                                    float(run.ladder_tail_spread(list(o["lad"][k, j])))))
            del recs_last
        so, sr = score_cells(orig, lam), score_cells(ritz, lam)
        a, b = summarize(so), summarize(sr)
        fixed = [(k, i + 1) for k in range(ns) for i in range(6) if not so[k][i]["ok"] and sr[k][i]["ok"]]
        broke = [(k, i + 1) for k in range(ns) for i in range(6) if so[k][i]["ok"] and not sr[k][i]["ok"]]
        fails_r = [(k, c["pos"], round(c["e"], 4), round(c["mac"], 4), f"{c['tail']:.1e}", c["fam"])
                   for k in range(ns) for c in sr[k] if not c["ok"]]
        outB[s] = {"orig": a, "ritz": b, "fixed": fixed, "broke": broke, "ritz_fail_cells": fails_r,
                   "recon_max_rel": max(recon), "rotation_max": max(rot) if rot else None, "cond_max": max(cond),
                   "seconds": time.perf_counter() - t0,
                   "cells": {"orig": so, "ritz": sr}}
        print(f"\n## {s}({ns}시드): 완전 원래 {a['complete']} → Ritz {b['complete']}; 자리별 정확·안정 원래 {a['ok_by_pos']} → "
              f"Ritz {b['ok_by_pos']}; 계열 순서 {a['fam_seq']} → {b['fam_seq']}; 실제 모드 ≠ 자리 {a['wrong_mode']} → "
              f"{b['wrong_mode']}", flush=True)
        print(f"- e_λ 중앙(자리 1–6) 원래 {[pct(x) for x in a['e_med_by_pos']]} → Ritz {[pct(x) for x in b['e_med_by_pos']]}")
        print(f"- e_λ 최대(자리 1–6) 원래 {[pct(x) for x in a['e_max_by_pos']]} → Ritz {[pct(x) for x in b['e_max_by_pos']]}")
        print(f"- 고친 칸 {len(fixed)}, 잃은 칸 {len(broke)} {broke}; Ritz에서 틀린 칸 {fails_r}")
        print(f"- 재구성(순차 직교화 Λ 대 기록, μ 재계산) 최대 상대차 {max(recon):.1e}; 회전 최대 "
              f"{(max(rot) if rot else float('nan')):.2e}; 질량 그람 조건수 최대 {max(cond):.2e}; {time.perf_counter() - t0:.0f} s",
              flush=True)
    RES["B"] = {s: {k: v for k, v in o.items() if k != "cells"} for s, o in outB.items()}
    RES["B_cells"] = {s: o["cells"] for s, o in outB.items()}


# ── C. PS(+1) 스팬의 Rayleigh–Ritz(새 형상) ───────────────────────────────────────────────────
if "C" in PARTS:
    print("\n# C. PS 단계 1–7 스팬의 Rayleigh–Ritz(새 형상, B2 도구 rr_rows) — 정렬(+1)도 같은 채점", flush=True)
    outC = {}
    for s in NEW:
        kw = run.e36_ps_settings(s)
        g = dict(kw["geometry"])
        lam = lamref_of(kw)
        shapes = ref_shapes(kw)
        recs = st.load(D, run.e36_ps_tag(s))
        ens = ex.load_ensembles(f"{D}/p5_params_{run.e36_ps_tag(s)}.npz", "exact", "mc", 7, nseeds(s), 128, 5, dev)
        fns = [ex._state_fn(e, None, None, g, CHUNK) for e in ens]
        clusters = [(k,) for k in range(1, len(shapes) + 1)]
        o = ex.rr_rows(f"ps_{s}", fns, kw, shapes, {k: lam[k] for k in range(1, 7)}, clusters, records=recs, device=dev,
                       chain=True)
        rows = o["rows"]
        by = {}
        for r in rows:
            by.setdefault(r["seed"], []).append(r)
        comp_rr = int(sum(all(r["rr_accurate"] and r["stable"] for r in rs) for rs in by.values()))
        comp_sorted = int(sum(all(r.get("sorted_accurate") for r in rs) for rs in by.values()))
        okpos = [int(sum(r["rr_accurate"] and r["stable"] for r in rows if r["rank"] == i)) for i in range(1, 7)]
        emed = [float(np.median([r["rr_e_lam"] for r in rows if r["rank"] == i])) for i in range(1, 7)]
        recon = max(x.get("rel_dlam_record", 0.0) for x in o["seeds"])
        outC[s] = {"rr_complete": comp_rr, "sorted_complete_accurate_no_ladder": comp_sorted, "rr_ok_by_pos": okpos,
                   "rr_e_med_by_pos": emed, "recon_max_rel": recon, "missing": [x["missing"] for x in o["seeds"]],
                   "rr_fail": ex.rr_summary(o)["rr_fail"]}
        print(f"## {s}: PS+1+Ritz 완전(정확·안정) {comp_rr}/{nseeds(s)}; 자리별 {okpos}; e_λ 중앙 {[pct(x) for x in emed]}; "
              f"정렬(+1) 정확(사다리 제외) 완전 {comp_sorted}; 빠진 모드 {[m_ for m_ in outC[s]['missing'] if m_]}; "
              f"재구성 최대 상대차 {recon:.1e}; 실패 갈래 {outC[s]['rr_fail']}", flush=True)
    RES["C"] = outC


# ── D. 스팬 MAC ────────────────────────────────────────────────────────────────────────────────
def span_mac(fns, kw, g, shapes, rank_tol=1e-10):
    Pa, Wa = p5n.quadrature(tuple(kw["audit_grid"]), dev, g)
    with torch.no_grad():
        U = torch.stack([f(Pa)[:, :3] for f in fns], 1).cpu().numpy()      # (n_s, m, 3, n)
    w = Wa.cpu().numpy()
    out = np.zeros((U.shape[0], len(shapes)))
    for s_ in range(U.shape[0]):
        M = np.einsum("ain,n,bin->ab", U[s_], w, U[s_])
        d = 1.0 / np.sqrt(np.diag(M))
        ev, V = np.linalg.eigh(M * np.outer(d, d))
        keep = ev >= rank_tol * ev.max()
        for k, R_ in enumerate(shapes):
            b = np.einsum("ain,n,in->a", U[s_], w, R_) * d
            c = V[:, keep].T @ b
            out[s_, k] = float(np.sum(c ** 2 / ev[keep]) / np.einsum("in,n,in->", R_, w, R_))
    return out


if "D" in PARTS:
    print("\n# D. 스팬 MAC — 학습한 망 전부의 스팬이 FEM 모드 k를 담는 몫(질량, 감사 격자)", flush=True)
    outD = {}
    for s in rj.E37_STRUCTURES:
        kw = rj.e37_settings(s)
        g = dict(kw["geometry"]) if kw["geometry"] else None
        shapes = ref_shapes({**kw, "geometry": g})
        z = np.load(f"{D}/p5_params_{rj.e37_tag(s)}.npz")
        ens = []
        for k in range(1, 7):
            e = p5n.EnsembleVecMLP3D(rj.E37_SEEDS, 128, 5, seed=0, device=dev)
            for n_ in list(e.params):
                e.params[n_] = torch.as_tensor(z[f"joint_mc_n{k}_{n_}"], device=dev)
            ens.append(e)
        sm = span_mac([ex._state_fn(e, None, None, g, CHUNK) for e in ens], kw, g, shapes)
        res = {"e37_span6": sm}
        line = f"## {s}: E37 망 6개 스팬 — " + ", ".join(
            f"모드 {k + 1} 중앙 {np.median(sm[:, k]):.4f}(최소 {sm[:, k].min():.4f}, 최대 {sm[:, k].max():.4f})" for k in range(8))
        print(line, flush=True)
        if s in NEW:
            kwp = run.e36_ps_settings(s)
            ensp = ex.load_ensembles(f"{D}/p5_params_{run.e36_ps_tag(s)}.npz", "exact", "mc", 7, nseeds(s), 128, 5, dev)
            fns = [ex._state_fn(e, None, None, g, CHUNK) for e in ensp]
            s6, s7 = span_mac(fns[:6], kwp, g, shapes), span_mac(fns, kwp, g, shapes)
            res.update({"ps_span6": s6, "ps_span7": s7})
            print(f"   PS 단계 1–6 스팬의 모드 6: 중앙 {np.median(s6[:, 5]):.4f}(최소 {s6[:, 5].min():.4f}); "
                  f"단계 1–7: 중앙 {np.median(s7[:, 5]):.4f}(최소 {s7[:, 5].min():.4f}); "
                  f"모드 6이 0.9 미만인 시드 1–6 {int((s6[:, 5] < 0.9).sum())}, 1–7 {int((s7[:, 5] < 0.9).sum())}", flush=True)
        outD[s] = {k: v.tolist() for k, v in res.items()}
    RES["D"] = outD


# ── E. 학습 반복 시간 ─────────────────────────────────────────────────────────────────────────
if "E" in PARTS:
    print("\n# E. 학습 반복 시간(ms/반복, dgx01, 20시드 lb05, 계열 단계 1과 4, 120회)", flush=True)
    base = run.e36_base("lb05")
    g = dict(base["geometry"])
    B0 = int(base["mc_points"])
    stored = family_nets("lb05", "minus", 3)
    outE = {}
    for label, n in (("pairB_E36", B0 + B0 % 2), ("pair2B0_E38", 2 * B0)):
        for stage in (1, 4):
            kws = dict(n_modes=stage, n_seeds=20, iters=120, width=128, depth=5, geometry=g, resample_every=1,
                       resample_seed=5, audit_grid=tuple(base["audit_grid"]), grid=tuple(base["audit_grid"]),
                       snapshot_every=10 ** 6, device=dev, sector="minus", mc_points=n, mc_paired=True, seed=0)
            if stage > 1:
                kws.update(stored=stored, stored_iters=1, stored_paired=True)
            torch.cuda.synchronize()
            r = p5n.solve_p5_neural(**kws)
            sec = float(r["stage_seconds"][-1])
            outE[f"{label}_stage{stage}"] = sec / 120 * 1000
            print(f"- {label}, 단계 {stage}: {sec / 120 * 1000:.0f} ms/반복(감사 이력 2회 포함)", flush=True)
    RES["E"] = outE


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


tag = "".join(sorted(PARTS))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"e38_prep_diag_{tag}.json"), "w", encoding="utf-8") as f:
    json.dump(_jsonable(RES), f, ensure_ascii=False)
print("done")
