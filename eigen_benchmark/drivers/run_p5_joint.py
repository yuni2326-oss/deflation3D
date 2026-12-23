"""E37 — 공동 부분공간(블록) 신경 고유해석 대조군(사전규정 docs/paper4-p5/2026-12-07-p5-e37-prespecification.md).

망 m = 6개를 함께 학습해 현재 구적의 Rayleigh–Ritz 자취를 줄이는 해법(`neural.p5_joint`)을 E36과 같은 형상·시드·설정에서
돌린다. 기록의 꼴은 `run_p5_neural.grid_v2`와 같고(자리 r = Ritz 값의 오름차순 r번째), E35·E36의 판독(`parity`·`mac_ref`·
`best_ref_mode`)이 붙는다. 채점과 판정은 E36의 자리 채점(`p5_stats.e36_position_ok`)을 그대로 쓴다.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import manifest
from . import run_p5_neural as run

E37_PRESPEC = "docs/paper4-p5/2026-12-07-p5-e37-prespecification.md"
E37_M = 6
E37_STRUCTURES = ("lb04",) + tuple(run.E36_NEW)
E37_SEEDS = 10


def joint_v2(outdir=None, tau: float | None = None, tag: str = "joint", geometry=None,
             ref_name: str = "p5_reference", ref_level=None, audit_grid=None, check_grids=None,
             mc_points: int | None = None, mc_resample_every: int = 1, n_modes: int = E37_M,
             n_seeds: int | None = None, iters: int | None = None, width: int = 128, depth: int = 5,
             device=None, quick: bool = False, save_params: bool = False, save_hist: bool = False,
             bc: str = "clamped_x0", normalize_input: bool = False) -> dict:
    """공동 부분공간 풀이 한 번과 채점. 산출 이름은 `grid_v2`와 같다(`p5_neural_<tag>.csv`·`_records.jsonl`, manifest,
    `p5_params_<tag>.npz`, `p5_hist_<tag>.npz`). 채점: 자리 r의 Ritz 형상과 참조 모드 1..n_modes의 질량 MAC 최댓값 모드,
    e_λ는 참조 모드 r 대비, 수렴 게이트는 감사 격자 Ritz 값 r의 꼬리 변화(τ), 사다리 꼬리 폭은 Ritz 값 r의 사다리."""
    from ..neural import p5_joint as pj
    if tau is None:
        raise ValueError("τ를 준다(보조 분류) — 형상 계열의 보정 파일에서 읽는다")
    d = manifest.ensure_outdir(outdir, default=manifest.P5_OUTDIR)
    launch = manifest.launch_provenance()
    n_seeds = run.GRID_SEEDS_A if n_seeds is None else int(n_seeds)
    iters = run.GRID_ITERS if iters is None else int(iters)
    snap = 25
    if quick:
        iters, width, depth, snap = 20, 16, 2, 2
    ref = run._reference(d, ref_name)
    if max(int(k_) for k_ in ref) < n_modes:
        raise ValueError(f"{ref_name}에 모드 1–{n_modes}의 참조가 없다")
    lam1 = float(ref[1]["lam_star"])
    audit = tuple(int(v) for v in audit_grid)
    shapes_all = run._reference_shapes(max(n_modes, max(int(k_) for k_ in ref)), audit, geometry, bc,
                                       start_vector="ones", level=ref_level)
    shapes_ref = shapes_all[:n_modes]
    mirror = run._audit_mirror_perm(audit, geometry)
    out = pj.solve_p5_joint(n_modes=n_modes, n_seeds=n_seeds, iters=iters, width=width, depth=depth,
                            snapshot_every=snap, geometry=geometry, device=device, audit_grid=audit,
                            check_grids=check_grids, mc_points=mc_points, resample_every=mc_resample_every,
                            heartbeat_every=run.HEARTBEAT_ITERS, bc=bc, normalize_input=normalize_input,
                            return_params=save_params)
    w = out["w"]
    recs, rows = [], []
    for r_ in range(1, n_modes + 1):
        target = float(ref[r_]["lam_star"])
        cnt = {k: 0 for k in run.OUTCOMES_V2}
        for s in range(n_seeds):
            lam = float(out["lam"][s, r_ - 1])
            phi = out["shapes"][r_ - 1][s]
            macs = [run._mass_mac(phi, R, w) for R in shapes_ref]
            j = int(np.nanargmax(macs)) + 1
            mac = float(macs[j - 1])
            e = abs(lam - target) / target if math.isfinite(lam) else float("nan")
            tv = run.tail_variation(out["hist"][:, :, r_ - 1], s)
            conv = tv < tau
            oc = run.classify_v2(lam, lam1, j, r_, mac, e, conv)
            cnt[oc] += 1
            lad = None if out["lam_ladder"] is None else [float(v) for v in out["lam_ladder"][s, r_ - 1]]
            spr = None if lad is None else run.ladder_tail_spread(lad)
            macs_all = [float(run._mass_mac(phi, R, w)) for R in shapes_all]
            recs.append({"problem": "P5", "arm": out["arm"], "condition": "mc", "mode": r_, "seed": s,
                         "outcome": oc, "matched_mode": j, "mac": mac, "e_lam": e, "Lam": lam,
                         "Lam_train": float(out["lam_train"][s, r_ - 1]), "Lam_ref": target, "converged": conv,
                         "tail_variation": tv, "tau": tau, "lam_margin": lam / lam1 - 1.0,
                         "lam_ladder": lad, "ladder_tail_spread": spr,
                         "sector": None, "mc_paired": False, "parity": run.reflection_parity(phi, w, mirror),
                         "mac_ref": macs_all, "best_ref_mode": int(np.nanargmax(macs_all)) + 1})
        lad_r = [rec["ladder_tail_spread"] for rec in recs if rec["mode"] == r_]
        rows.append({"problem": "P5", "arm": out["arm"], "condition": "mc", "mode": r_, "n": n_seeds,
                     "iters": iters, **{k: cnt[k] for k in run.OUTCOMES_V2},
                     "p_correct": cnt["correct"] / n_seeds, "tau": tau,
                     # 한 번의 학습이 모든 자리를 낸다 — 학습 초는 자리 1의 행에만 둔다(합이 비용이 되게).
                     "seconds": float(out["seconds"]) if r_ == 1 else 0.0,
                     "audit_grid": "x".join(map(str, audit)),
                     "ladder_spread_median": (float(np.median(lad_r)) if lad_r and lad_r[0] is not None
                                              else None),
                     "width": width, "depth": depth})
        print(f"[p5 joint] 자리 {r_}: correct {cnt['correct']}/{n_seeds}  invalid {cnt['invalid_quadrature']}  "
              f"basin {cnt['lower_mode_basin']}  spur {cnt['spurious']}  nc {cnt['non_converged']}", flush=True)
    manifest.write_csv(os.path.join(d, f"p5_neural_{tag}.csv"), rows)
    manifest.write_jsonl(os.path.join(d, f"p5_neural_{tag}_records.jsonl"), recs)
    if save_params and out.get("params") is not None:
        np.savez_compressed(os.path.join(d, f"p5_params_{tag}.npz"),
                            **{f"joint_mc_n{k + 1}_{name}": v for k, pm in enumerate(out["params"])
                               for name, v in pm.items()})
    if save_hist:
        np.savez_compressed(os.path.join(d, f"p5_hist_{tag}.npz"), snapshot_every=snap, hist=out["hist"])
    manifest.write_json(os.path.join(d, f"manifest_p5_neural_{tag}.json"), manifest.build({
        "driver": "run_p5_joint.joint_v2", "quick": bool(quick), "tag": tag, "launch": launch,
        "prespecification": E37_PRESPEC, "geometry": run._geometry_record(geometry), "bc": bc,
        "reference": ref_name, "reference_level": None if ref_level is None else list(ref_level),
        "input_scaling": "per-axis [0,1]^3" if normalize_input else "raw",
        "mc_points": mc_points, "mc_resample_every": mc_resample_every,
        "train_grid": f"uniform Monte Carlo, {mc_points} points, redrawn every {mc_resample_every} iterations",
        "n_modes": n_modes, "n_seeds": n_seeds, "iters": iters, "architecture": [width, depth],
        "audit_grid": list(audit), "check_grids": out["check_grids"], "seconds": out["seconds"],
        "tau": tau, "rayleigh_tol": run.RAYLEIGH_TOL, "classification_order": list(run.OUTCOMES_V2),
        "scoring": "position r = r-th Ritz value on the audit grid; matched mode = largest mass MAC over reference "
                   "modes 1..n_modes; e_lambda against reference mode r; 'mac_ref' over all reference modes",
        "disclosure": out["disclosure"], "save_hist": bool(save_hist)}))
    return {"rows": rows, "tau": tau, "verdicts": {}, "outdir": d}


def e37_tag(structure: str) -> str:
    if structure not in E37_STRUCTURES:
        raise ValueError(f"E37 형상은 {E37_STRUCTURES} 중 하나다: {structure!r}")
    return f"e37_{structure}_joint"


def e37_settings(structure: str) -> dict:
    """그 형상의 첫 통과 설정(`run_p5_neural.e36_base`)에서 공동 부분공간 풀이에 쓰는 값만 옮긴다 — 형상·참조·감사 격자·
    사다리·MC 점 수(독립 표본, 첫 통과의 B)·폭·깊이·반복 수. 시드는 10개(0–9)다."""
    base = run.e36_base(structure)
    if structure not in E37_STRUCTURES:
        raise ValueError(f"E37 형상은 {E37_STRUCTURES} 중 하나다: {structure!r}")
    return {"tag": e37_tag(structure), "geometry": base.get("geometry"), "ref_name": base["ref_name"],
            "ref_level": base.get("ref_level"), "audit_grid": tuple(base["audit_grid"]),
            "check_grids": [tuple(g_) for g_ in base["check_grids"]], "mc_points": int(base["mc_points"]),
            "mc_resample_every": int(base.get("mc_resample_every", 1)), "n_modes": E37_M, "n_seeds": E37_SEEDS,
            "save_params": True, "save_hist": True}


def e37_run(structure: str, outdir=None, device=None) -> dict:
    """E37 실행 하나. τ(보조 분류)와 참조가 출력 폴더에 있어야 한다."""
    d = manifest.ensure_outdir(outdir, default=manifest.P5_OUTDIR)
    tau = run._tau_of(d, run.E36_TAU)
    return joint_v2(outdir=d, device=device, tau=tau, **e37_settings(structure))


def e37_summary(recs: list, lam_ref: dict, m: int = E37_M, seconds: float | None = None) -> dict:
    """한 형상의 판독 — 자리별 정확·안정 수와 완전 시드 수(E36과 같은 자리 채점), 자리별 실제 모드, |패리티| 최솟값."""
    from . import p5_stats as st
    by = {}
    for r in recs:
        by.setdefault(int(r["seed"]), {})[int(r["mode"])] = r
    seq = {s_: [by[s_][k] for k in range(1, m + 1)] for s_ in sorted(by)}
    pos = st._e36_positions(seq, lam_ref, m)
    best = {str(k): {} for k in range(1, m + 1)}
    for rs in seq.values():
        for k, r in enumerate(rs, start=1):
            b = str(r["best_ref_mode"])
            best[str(k)][b] = best[str(k)].get(b, 0) + 1
    par = [abs(float(r["parity"])) for rs in seq.values() for r in rs if r.get("parity") is not None]
    return {"m": m, "joint": {**st._e36_counts(pos, m), "best_ref_mode_by_position": best,
                              "parity_min_abs": float(min(par)) if par else None},
            "complete": {str(s_): v for s_, v in st._e36_complete(pos, m).items()},
            "gpu_seconds": seconds}


def e37_verdict(data_dir: str, outdir: str | None = None) -> dict:
    """형상마다의 판독을 `p5_e37_summary.json`과 manifest로 남긴다(기록이 있는 형상만)."""
    import json
    from . import p5_stats as st
    res = {}
    for s in E37_STRUCTURES:
        tag = e37_tag(s)
        if not os.path.exists(os.path.join(data_dir, f"p5_neural_{tag}_records.jsonl")):
            continue
        ref = run._reference(data_dir, run.E36_REF[s])
        man = os.path.join(data_dir, f"manifest_p5_neural_{tag}.json")
        secs = json.load(open(man, encoding="utf-8")).get("seconds") if os.path.exists(man) else None
        res[s] = e37_summary(st.load(data_dir, tag), {int(k): float(v["lam_star"]) for k, v in ref.items()},
                             seconds=secs)
    d = data_dir if outdir is None else outdir
    manifest.write_json(os.path.join(d, "p5_e37_summary.json"), res)
    manifest.write_json(os.path.join(d, "manifest_p5_e37_summary.json"), manifest.build({
        "driver": "run_p5_joint.e37_verdict", "prespecification": E37_PRESPEC,
        "accurate": "gate-free at Ritz position r: MAC >= 0.9 with FEM mode r, e_lambda <= 0.05 against lambda_r; "
                    "stable: ladder tail spread <= 1e-3", "m": E37_M}))
    return res
