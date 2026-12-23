"""E38의 보조 판독(판정에 쓰지 않는다). 학습 없음 — 저장된 망(`p5_params_*.npz`)을 잰다. 망은 공개하지 않으므로 출력을 함께 둔다.

R. SF-2B 망의 계열별 Rayleigh–Ritz. 자료 전 진단 B(`e38_prep_diag.py`)와 같은 도구·채점을 E38 사슬
   (minus 4 + plus 3)에 쓴다. 계열마다 망 스팬에서 Ritz를 풀고(감사 격자) Ritz 값으로 두 계열을 합쳐 앞 6개를 채점한다
   (FEM 모드 i와 MAC ≥ 0.9, e_λ ≤ 0.05, 사다리 꼬리 폭 ≤ 10⁻³; 사다리는 Ritz 계수를 고정하고 잰다). 같은 채점으로 원래
   SF-2B 병합도 기록에서 다시 세어 판정 파일과 맞는지 본다.
S. 자리 1·3(m1, m2)의 변형에너지 분해(원고 Note S2의 막·굽힘·면외·교차, `p5_exploit.strain_split`). SF-2B(E38), SF-B
   (E36), 대조(lb04 첫 통과 `e31_lb04_fp`, lb05 첫 통과 `e21lb_exact_mc1`, lb055h12 PS `e36_lb055h12_ps`)의 같은 시드·같은
   모드와 FEM 참조 모드 1·3을 감사 격자에서 잰다. 몫마다 같은 함수의 질량(ρ∫|u|²)으로 나눠 Λ 기여로 적는다. 넷의 합을
   `rq_from_state`와 기록 Λ에 맞춰 채점된 함수와 같은 함수인지 확인한다.

실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_aux.py R > docs/paper4-p5/posthoc/e38_aux_R.txt (S도 같다)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from eigen_benchmark.neural import p5_neural as p5n  # noqa: E402
from eigen_benchmark.drivers import p5_exploit as ex, p5_stats as st, run_p5_neural as run  # noqa: E402

torch.set_default_dtype(torch.float64)
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = "docs/_generated/data/paper4"
SHAPES = run.E38_STRUCTURES
PARTS = set(sys.argv[1:]) or {"R", "S"}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, f"e38_aux_{''.join(sorted(PARTS))}.json")
CHUNK = 50000
CTRL = {"lb04": ("e31_lb04_fp", 6, "첫 통과"), "lb05": ("e21lb_exact_mc1", 6, "첫 통과"),
        "lb055h12": ("e36_lb055h12_ps", 7, "PS")}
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


def sector_nets(s, c, depth, tag_of):
    h = float(run.e36_base(s)["geometry"]["h"])
    return ex.load_ensembles(f"{D}/p5_params_{tag_of(s, c, depth)}.npz", "exact", "mc", depth, nseeds(s), 128, 5, dev,
                             sector=c, zmirror=h)


def rec_by_seed(tag, mode):
    return {int(r["seed"]): r for r in st.load(D, tag) if int(r["mode"]) == int(mode)}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


# ── R. 계열별 Rayleigh–Ritz(자료 전 진단 B와 같은 함수) ───────────────────────────────────────
def ritz_family(fns, kw, g, rungs):
    """계열 스팬의 Ritz: μ, Ritz 함수의 감사 격자 변위, 사다리 Λ(계수 고정), 순차 재구성 Λ, 회전·조건수."""
    Pa, Wa = p5n.quadrature(tuple(kw["audit_grid"]), dev, g)
    Ea = p5n.young_at(Pa, g)
    nu, rho = float(g["nu"]), float(g["rho"])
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
    lad = np.stack(lad, -1)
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
                          "best": int(np.nanargmax(macs)) + 1, "tail": float(tail), "acc": bool(acc),
                          "ok": bool(acc and stab)})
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


if "R" in PARTS:
    print("# R. SF-2B 망의 계열별 Rayleigh–Ritz(minus 4 + plus 3, 감사 격자) — 원래 병합과 같은 채점", flush=True)
    outR = {}
    summ = json.load(open(f"{D}/p5_e38_summary.json", encoding="utf-8"))["shapes"]
    for s in SHAPES:
        t0 = time.perf_counter()
        kw = run.e38_settings(s, "minus", 1, data_dir=D)
        g = dict(kw["geometry"])
        lam = lamref_of(kw)
        shapes = ref_shapes(kw)
        rungs = [tuple(r) for r in kw["check_grids"]]
        ns = nseeds(s)
        orig, ritz, recon, rot, cond = {k: [] for k in range(ns)}, {k: [] for k in range(ns)}, [], [], []
        for c, depth in (("minus", 4), ("plus", 3)):
            nets = sector_nets(s, c, depth, run.e38_tag)
            fns = [ex._state_fn(e, None, None, g, CHUNK) for e in nets]
            o = ritz_family(fns, kw, g, rungs)
            recs = [rec_by_seed(run.e38_tag(s, c, j), j) for j in range(1, depth + 1)]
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
        so, sr = score_cells(orig, lam), score_cells(ritz, lam)
        a, b = summarize(so), summarize(sr)
        fixed = [(k, i + 1) for k in range(ns) for i in range(6) if not so[k][i]["ok"] and sr[k][i]["ok"]]
        broke = [(k, i + 1) for k in range(ns) for i in range(6) if so[k][i]["ok"] and not sr[k][i]["ok"]]
        fails_r = [(k, c["pos"], round(c["e"], 4), round(c["mac"], 4), f"{c['tail']:.1e}", c["fam"], c["best"])
                   for k in range(ns) for c in sr[k] if not c["ok"]]
        verdict_complete = int(summ[s]["sf2b"]["complete_accurate_stable"])
        outR[s] = {"orig": a, "ritz": b, "fixed": fixed, "broke": broke, "ritz_fail_cells": fails_r,
                   "orig_complete_matches_verdict": a["complete"] == verdict_complete,
                   "recon_max_rel": max(recon), "rotation_max": max(rot) if rot else None, "cond_max": max(cond),
                   "seconds": time.perf_counter() - t0, "cells": {"orig": so, "ritz": sr}}
        print(f"\n## {s}({ns}시드): 완전 원래 {a['complete']}(판정 파일 {verdict_complete}) → Ritz {b['complete']}; "
              f"자리별 정확·안정 원래 {a['ok_by_pos']} → Ritz {b['ok_by_pos']}; 계열 순서 {a['fam_seq']} → {b['fam_seq']}; "
              f"실제 모드 ≠ 자리 {a['wrong_mode']} → {b['wrong_mode']}", flush=True)
        print(f"- e_λ 중앙(자리 1–6) 원래 {[pct(x) for x in a['e_med_by_pos']]} → Ritz {[pct(x) for x in b['e_med_by_pos']]}")
        print(f"- e_λ 최대(자리 1–6) 원래 {[pct(x) for x in a['e_max_by_pos']]} → Ritz {[pct(x) for x in b['e_max_by_pos']]}")
        print(f"- 고친 칸 {len(fixed)} {fixed}, 잃은 칸 {len(broke)} {broke}; Ritz에서 틀린 칸(시드, 자리, e_λ, MAC, 꼬리, 계열, "
              f"실제 모드) {fails_r}")
        print(f"- 재구성(순차 직교화 Λ 대 기록, μ 재계산) 최대 상대차 {max(recon):.1e}; 회전 최대 "
              f"{(max(rot) if rot else float('nan')):.2e}; 질량 그람 조건수 최대 {max(cond):.2e}; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
        torch.cuda.empty_cache()
    RES["R"] = {s: {k: v for k, v in o.items() if k != "cells"} for s, o in outR.items()}
    RES["R_cells"] = {s: o["cells"] for s, o in outR.items()}


# ── S. 자리 1·3의 변형에너지 분해 ─────────────────────────────────────────────────────────────
def parts_of(S, grid, g, Wa):
    """(Λ 기여 넷: 몫/질량, rq_from_state의 Λ) — 시드마다."""
    rho = float(g["rho"])
    sp = ex.strain_split(S, grid, g)
    mass = (rho * (S[:, :3] ** 2).sum(1) * Wa).sum(-1).cpu().numpy()
    nu, E = float(g["nu"]), float(g["E"])
    lam_chk = torch.vmap(lambda f_: p5n.rq_from_state(f_, Wa, nu, E, rho))(S).cpu().numpy()
    return {k: sp[k] / mass for k in ex.STRAIN_PARTS}, lam_chk


if "S" in PARTS:
    print("\n# S. 자리 1·3(m1, m2)의 변형에너지 분해 — 막·굽힘·면외·교차, Λ 기여(몫/질량), 감사 격자", flush=True)
    outS = {}
    for s in SHAPES:
        t0 = time.perf_counter()
        kw = run.e38_settings(s, "minus", 1, data_dir=D)
        g = dict(kw["geometry"])
        lam = lamref_of(kw)
        grid = tuple(int(v) for v in kw["audit_grid"])
        Pa, Wa = p5n.quadrature(grid, dev, g)
        ns = nseeds(s)
        arms = {}
        with torch.no_grad():
            for name, tag_of in (("SF-2B", run.e38_tag), ("SF-B", run.e36_tag)):
                ens = sector_nets(s, "minus", 2, tag_of)
                raws = [ex._state_fn(e, None, None, g, CHUNK)(Pa) for e in ens]
                arms[name] = {1: (raws[0], rec_by_seed(tag_of(s, "minus", 1), 1)),
                              3: (ex._stage_output(raws, Wa, "exact"), rec_by_seed(tag_of(s, "minus", 2), 2))}
                del raws
            tag, nm, cname = CTRL[s]
            ens = ex.load_ensembles(f"{D}/p5_params_{tag}.npz", "exact", "mc", nm, ns, 128, 5, dev)
            raws = [ex._state_fn(e, None, None, g, CHUNK)(Pa) for e in ens[:3]]
            arms[cname] = {1: (raws[0], rec_by_seed(tag, 1)), 3: (ex._stage_output(raws, Wa, "exact"), rec_by_seed(tag, 3))}
            del raws
            fem = ex._fem_states((1, 3), grid, g, tuple(kw["ref_level"]), dev)
        res = {"lam_ref": {1: lam[1], 3: lam[3]}, "control": tag, "grid": list(grid)}
        for pos in (1, 3):
            fp, flam = parts_of(fem[pos], grid, g, Wa)
            ref = {k: float(v[0]) for k, v in fp.items()}
            res[f"fem_{pos}"] = {"parts": ref, "lam_grid": float(flam[0]), "lam_parts": float(sum(ref.values()))}
            print(f"\n## {s} 자리 {pos}: FEM 모드 {pos} λ* {lam[pos]:.6g}, 감사 격자 Λ {flam[0]:.6g}; Λ 기여 "
                  + ", ".join(f"{k} {ref[k]:.5g}({ref[k] / sum(ref.values()):.1%})" for k in ex.STRAIN_PARTS), flush=True)
            for name, d in arms.items():
                S_, recs = d[pos]
                p, lchk = parts_of(S_, grid, g, Wa)
                tot = sum(p.values())
                lrec = np.array([float(recs[k]["Lam"]) for k in range(ns)])
                e = (tot - lam[pos]) / lam[pos]
                exc = {k: (p[k] - ref[k]) / lam[pos] for k in ex.STRAIN_PARTS}       # 몫별 초과(λ*로 나눔)
                ok = np.array([st.e36_position_ok(recs[k], pos, lam) for k in range(ns)])
                row = {"parts": {k: p[k].tolist() for k in ex.STRAIN_PARTS}, "e_lam": e.tolist(),
                       "excess_over_lam": {k: v.tolist() for k, v in exc.items()},
                       "check_parts_vs_rq_max_rel": float(np.max(np.abs(tot - lchk) / np.abs(lchk))),
                       "check_rq_vs_record_max_rel": float(np.max(np.abs(lchk - lrec) / np.abs(lrec))),
                       "accurate": ok.tolist()}
                res[f"{name}_{pos}"] = row
                fail = ~ok
                med = {k: float(np.median(v)) for k, v in exc.items()}
                share = {k: float(np.median(v / np.where(np.abs(e) > 0, e, np.nan))) for k, v in exc.items()}
                line = (f"- {name}: e_λ 중앙 {pct(np.median(e))}(최대 {pct(e.max())}); 몫별 초과 중앙(/λ*) "
                        + ", ".join(f"{k} {100 * med[k]:+.2f}%" for k in ex.STRAIN_PARTS)
                        + "; 초과 가운데 몫의 비 중앙 " + ", ".join(f"{k} {share[k]:+.2f}" for k in ex.STRAIN_PARTS))
                if fail.any():
                    line += ("; 틀린 칸 " + str(int(fail.sum())) + "개의 몫별 초과 중앙 "
                             + ", ".join(f"{k} {100 * float(np.median(exc[k][fail])):+.2f}%" for k in ex.STRAIN_PARTS))
                line += (f" | 검산: 넷의 합 대 rq {row['check_parts_vs_rq_max_rel']:.1e}, rq 대 기록 Λ "
                         f"{row['check_rq_vs_record_max_rel']:.1e}")
                print(line, flush=True)
        res["seconds"] = time.perf_counter() - t0
        outS[s] = res
        print(f"- {s}: {res['seconds']:.0f} s", flush=True)
        del arms, fem
        torch.cuda.empty_cache()
    RES["S"] = outS

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(_jsonable(RES), f, ensure_ascii=False, indent=1)
print(f"\n저장 {os.path.basename(OUT)}", flush=True)
