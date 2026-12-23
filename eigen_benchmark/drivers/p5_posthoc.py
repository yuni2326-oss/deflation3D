"""P5 원고 r4의 사후 판독 — 커밋된 레코드만 읽어 `p5_posthoc.json`에 쓴다. 판정이 아니다.

r3 종합 검토(2026-10-29)가 요청한 재집계다. 새 학습 계산은 없다.

1. **감사 격자와 사다리 최상단의 거리** d_audit = |Λ_1 − Λ_n|/|Λ_n|. 사다리 꼬리 폭 s(원고 식 7)는 마지막 세 칸만 보므로
   보고되는 감사 Λ(첫 칸)를 검사하지 않는다 — (1.20, 1.00, 1.00, 1.00)은 s = 0이다. 모든 사다리에서 안정 셀의 d_audit
   분포를 내고, 고유값을 최상단 값으로 바꿔도 선택·재풀이 울림·순서 검사·채점이 같은지 본다.
2. **순서 검사의 분모.** 뒤 단계 i > j가 사다리를 통과하고(s ≤ 10⁻³) 감사 Λ가 (1 − t)Λ_j 아래면 j를 울린다. 검사할 수 있는
   정확 셀(뒤에 안정한 단계가 있는 셀), 비종단 더 높은 모드, 비종단 그 밖 부정확, 마지막 단계의 부정확을 따로 센다.
3. **정렬 판독.** 한 사다리의 출력을 감사 Λ 순으로 다시 세워 순위로 채점한다(추가 학습 없음). 첫 통과·원 설정·프로토콜
   사슬을 견주고, 정렬 뒤에 남는 실패를 부류(마지막 단계의 건너뜀, 혼합, 고유값 오차)로 나눈다.
4. **Table S16의 재정의.** "저장 모드가 맞다"를 δ² 문턱 대신 참조 형상 식별(앞 단계 j < k가 모두 모드 j와 MAC ≥ 0.9)로
   정하고 δ²를 다시 요약한다(`p5_exploit_span_error.csv`).
"""
from __future__ import annotations

import csv
import json
import math
import os

import numpy as np

from . import p5_stats as st

DATA_DIR = st.DATA_DIR
OUT = "p5_posthoc.json"
ORDER_T = 0.05

# 사다리 — (태그, arm, 조건). 기준 구조 원 설정(v2)은 사다리를 남기지 않았으므로 같은 설정으로 다시 잰 E7(재현 비트 단위)을 쓴다.
ORIGINAL = {"(i)": ("e7_ladder_a", "exact", "resampled"), "(ii)": ("e13a_thick", "exact", "resampled"),
            "(iii)": ("e13b_clamped2", "exact", "resampled"), "(iv)": ("e16sq_exact", None, None),
            "(v)": ("e18_exact", None, None), "(vi)": ("e21lb_exact", None, None), "(vii)": ("e22bi_exact", None, None),
            "(viii)": ("e25tb_exact", None, None)}
ORIGINAL_V2 = ("v2", "exact", "resampled")
FIRST = {"(i)": "e15b", "(ii)": "e26_thick_mc", "(iii)": "e26_cc_mc", "(iv)": "e27_sq_mc", "(v)": "e26_near_mc",
         "(vi)": "e21lb_exact_mc1", "(vii)": "e26_bi_mc", "(viii) raw": "e26_tb_raw_mc", "(viii) normalized": "e25tb_protocol"}
S16_RUNS = {"(i)": "e15b", "(ii)": "e26_thick_mc", "(iii)": "e26_cc_mc", "(v)": "e26_near_mc", "(vi)": "e21lb_exact_mc1",
            "(vii)": "e26_bi_mc", "(viii)": "e26_tb_raw_mc"}


def _load(d, spec):
    t, arm, cond = (tuple(spec) + (None, None))[:3] if not isinstance(spec, str) else (spec, None, None)
    return st.load(d, t, arm=st.arm_key(arm) if arm else None, condition=cond)


def by_seed(recs) -> dict:
    out = {}
    for r in recs:
        out.setdefault(int(r["seed"]), {})[int(r["mode"])] = r
    return out


def d_audit(rec) -> float:
    lad = rec["lam_ladder"]
    return abs(lad[0] - lad[-1]) / abs(lad[-1])


def _val(rec, key: str) -> float:
    return rec["Lam"] if key == "audit" else rec["lam_ladder"][-1]


# ---------------------------------------------------------------- 1. 감사–최상단 거리

# 원고가 보고하지 않는 arm — 원시 저장 출력에 대각 뺄셈을 쓴 arm과 그 재직교 변형(E2·E8a·E11·E13·E14·E16sq·E18·E21lb·
# E22bi·E25tb의 대각 arm, v1·v2의 대각 arm). 2026-11-23부터 집계에서 뺀다. 저장 관행(감사 격자 직교화 저장 +
# 대각 뺄셈, arm 이름에 "orthogonalized storage")은 원고가 보고하므로 남는다.
UNREPORTED_ARMS = ("p5_neural_3d[diagonal projection]", "p5_neural_3d[reorth diagonal projection]")
# 원고(2.2절, Note S4)의 수는 뒤의 계열·공동 부분공간 실험을 뺀 모집단이다. 이 태그로 시작하는 기록은 세지 않는다.
LATER_RUNS = ("e35_", "e36_", "e37_", "e38_", "e39_")


def reported(rec) -> bool:
    return rec.get("arm") not in UNREPORTED_ARMS


def audit_distance(d: str = DATA_DIR) -> dict:
    """사다리가 있는 기록(부분 파일 제외)에서 안정 셀의 d_audit 분포. 원고가 보고하지 않는 arm(`UNREPORTED_ARMS`)은 빼고
    그 수를 따로 낸다. 뒤의 계열·공동 부분공간 실험(`LATER_RUNS`)은 세지 않는다. 강형식(pinn)은 따로 센다. 채점을 최상단 값으로
    바꿨을 때 정확이 뒤집히는 안정 셀 수도 낸다."""
    groups = {"variational": [], "strong_form": []}
    left_out = 0
    for name in sorted(os.listdir(d)):
        if not (name.startswith("p5_neural_") and name.endswith("_records.jsonl")) or name.endswith("_partial_records.jsonl"):
            continue
        tag = name[len("p5_neural_"):-len("_records.jsonl")]
        if not tag or tag.startswith(LATER_RUNS):      # 태그 없는 v1 탐색 실행(사다리 없음)과 뒤의 실험
            continue
        for r in st.load(d, tag):
            if r.get("lam_ladder"):
                if not reported(r):
                    left_out += 1
                    continue
                groups["strong_form" if "pinn" in tag else "variational"].append(r)
    out = {"unreported_arms_left_out": {"arms": list(UNREPORTED_ARMS), "cells": int(left_out)}}
    for g, recs in groups.items():
        stab = [r for r in recs if st._stable(r)]
        da = np.array([d_audit(r) for r in stab])
        acc = np.array([d_audit(r) for r in stab if st.accurate(r)])
        flips = 0
        for r in stab:
            if r["outcome"] == "invalid_quadrature":
                continue
            e_top = abs(r["lam_ladder"][-1] - r["Lam_ref"]) / r["Lam_ref"]
            flips += st.accurate(r) != (r["matched_mode"] == r["mode"] and r["mac"] >= 0.9 and e_top <= 0.05)
        out[g] = {"cells": len(recs), "stable": len(stab), **_dist(da, "stable"), **_dist(acc, "accurate_stable"),
                  "stable_above": {f"{v:g}": int((da > v).sum()) for v in (1e-3, 1e-2, 0.05)},
                  "accuracy_flips_at_top": int(flips)}
    return out


def _dist(x: np.ndarray, name: str) -> dict:
    if not len(x):
        return {f"{name}_n": 0}
    return {f"{name}_n": int(len(x)), f"{name}_median": float(np.median(x)), f"{name}_p99": float(np.percentile(x, 99)),
            f"{name}_max": float(x.max()), f"{name}_above_1e-3": int((x > 1e-3).sum())}


def ladder_group_distance(d: str = DATA_DIR) -> dict:
    """원 설정·첫 통과·끝까지 돈 프로토콜의 후보에서 안정하고 정확한 셀의 d_audit."""
    from .run_p5_neural import e28_candidates
    groups = {"original": [r for s in ORIGINAL.values() for r in _load(d, s)],
              "first_pass": [r for t in FIRST.values() for r in _load(d, t)],
              "end_to_end_candidates": [r for k in range(1, 7) for t in e28_candidates(k).values()
                                        for r in _load(d, t) if int(r["mode"]) == k]}
    out = {}
    for g, recs in groups.items():
        stab = [r for r in recs if st._stable(r)]
        out[g] = {"cells": len(recs), "stable": len(stab),
                  **_dist(np.array([d_audit(r) for r in stab]), "stable"),
                  **_dist(np.array([d_audit(r) for r in stab if st.accurate(r)]), "accurate_stable")}
    return out


def _stable_first(cands: dict, s_: int, key: str) -> str:
    order = list(cands)
    return min(order, key=lambda p_: (not st._stable(cands[p_][s_]), _val(cands[p_][s_], key), order.index(p_)))


def selection_equivalence(d: str = DATA_DIR) -> dict:
    """참조를 읽지 않는 선택과 울림을 감사 Λ 대신 최상단 Λ로 했을 때 달라지는 시드 수(달라진 시드의 정확 여부와 함께)."""
    from .run_p5_neural import e28_candidates, e28_near_candidates
    out = {}
    sel = json.load(open(os.path.join(d, st.E28_SELECTION), encoding="utf-8"))
    seln = json.load(open(os.path.join(d, st.E28_NEAR_SELECTION), encoding="utf-8"))
    for name, cand_fn, selection, stages in (("end_to_end", e28_candidates, sel, range(1, 7)),
                                             ("near_degenerate", e28_near_candidates, seln, (5, 6))):
        res = {}
        for k in stages:
            cands = {p_: {int(r["seed"]): r for r in _load(d, t) if r["mode"] == k} for p_, t in cand_fn(k).items()}
            diff, flags = [], {"audit": 0, "top": 0}
            for s_ in range(20):
                pa, pt = _stable_first(cands, s_, "audit"), _stable_first(cands, s_, "top")
                if pa != selection["stages"][str(k)]["choice"][str(s_)]:
                    raise ValueError(f"{name} 단계 {k} 시드 {s_}: 다시 고른 후보가 기록된 선택과 다르다")
                if pa != pt:
                    diff.append({"seed": s_, "audit": pa, "top": pt, "accurate_audit": bool(st.accurate(cands[pa][s_])),
                                 "accurate_top": bool(st.accurate(cands[pt][s_]))})
                for key, p_ in (("audit", pa), ("top", pt)):
                    f0 = _val(cands["first"][s_], key)
                    flags[key] += (f0 - _val(cands[p_][s_], key)) / f0 > st.E26_RESOLVE_TOL
            res[k] = {"picks_differ": diff, "flags": flags}
        out[name] = res
    picks = {"lbracket_raw": (("e21lb_exact_mc1", "e21lb_s6_raw_x4", "e21lb_s6_raw_ff"), 6),
             "lbracket_normalized": (("e21lb_exact_mc1_norm", "e21lb_s6_norm_x4", "e21lb_s6_norm_x4lo", "e21lb_s6_norm_ff"), 6),
             "lbracket_restarts": (tuple(f"e28_lb_s6_reinit{r}" for r in range(1, 5)), 6),
             **{f"cc_restarts_stage{k}": ((f"e28_cc_s{k}_first",) + tuple(f"e28_cc_s{k}_reinit{r}" for r in range(1, 5)), k)
                for k in (2, 3)}}
    for name, (tags, k) in picks.items():
        by = {t: {int(r["seed"]): r for r in _load(d, t) if r["mode"] == k} for t in tags}
        seeds = sorted(next(iter(by.values())))
        pa = {s_: min(by, key=lambda t: by[t][s_]["Lam"]) for s_ in seeds}
        pt = {s_: min(by, key=lambda t: by[t][s_]["lam_ladder"][-1]) for s_ in seeds}
        out[name] = {"picks_differ": [{"seed": s_, "audit": pa[s_], "top": pt[s_],
                                       "accurate_audit": bool(st.accurate(by[pa[s_]][s_])),
                                       "accurate_top": bool(st.accurate(by[pt[s_]][s_]))} for s_ in seeds if pa[s_] != pt[s_]]}
    resolves = {"e26_cc_mc_s2_ff": ("e26_cc_mc", 2), "e26_cc_mc_s3_ff": ("e26_cc_mc", 3), "e26_near_mc_s5_ff": ("e26_near_mc", 5),
                "e21lb_s6_raw_x4": ("e21lb_exact_mc1", 6), "e21lb_s6_raw_ff": ("e21lb_exact_mc1", 6),
                "e21lb_s6_norm_x4": ("e21lb_exact_mc1_norm", 6), "e21lb_s6_norm_x4lo": ("e21lb_exact_mc1_norm", 6),
                "e21lb_s6_norm_ff": ("e21lb_exact_mc1_norm", 6), "e21lb_s6_norm_w256": ("e21lb_exact_mc1_norm", 6),
                "e15b_s6_raw_ff": ("e15b", 6), **{f"e28_tb_s{k}_ff": ("e26_tb_raw_mc", k) for k in range(1, 7)}}
    rs = {}
    for t, (base, k) in resolves.items():
        f = {int(r["seed"]): r for r in _load(d, base) if r["mode"] == k}
        g = {int(r["seed"]): r for r in _load(d, t) if r["mode"] == k}
        fl = {key: sorted(s_ for s_ in f if (_val(f[s_], key) - _val(g[s_], key)) / _val(f[s_], key) > st.E26_RESOLVE_TOL)
              for key in ("audit", "top")}
        rs[t] = {"flagged_audit": len(fl["audit"]), "flagged_top": len(fl["top"]), "same": fl["audit"] == fl["top"]}
    out["resolve_flags"] = rs
    return out


# ---------------------------------------------------------------- 2–3. 순서 검사와 정렬 판독

def order_check(seeds: dict, t: float = ORDER_T, key: str = "audit", lamref: dict | None = None,
                override: dict | None = None) -> dict:
    """seeds: {시드: {단계: 기록}}. 뒤 단계가 사다리를 통과할 때만 울린다. 채점(정확·더 높은 모드·낮은 모드)은 기록으로만 교차한다.
    `override`는 {(시드, 단계): (짝 모드, MAC)} — 기록 밖에서 다시 채점한 단계(근축퇴 단면 단계 5의 Fourier 재풀이)."""
    c = {"cells": 0, "accurate": 0, "accurate_testable": 0, "accurate_flagged": 0, "nonterminal_higher": 0,
         "nonterminal_higher_flagged": 0, "nonterminal_lower": 0, "nonterminal_lower_flagged": 0,
         "nonterminal_other": 0, "nonterminal_other_flagged": 0, "terminal_inaccurate": 0, "terminal_lower": 0,
         "flagged": 0, "reordered_accurate": 0, "accurate_deepest_drop": 0.0, "flagged_min_drop": None,
         "higher_flagged_min_drop": None,
         "reorder_fail": {"beyond_modes": 0, "mixture": 0, "misaligned": 0, "eigenvalue": 0}}
    flags = []
    for s_, lad in sorted(seeds.items()):
        ks = sorted(lad)
        last = ks[-1]
        mm_mac = {k: (override or {}).get((s_, k), (lad[k]["matched_mode"], lad[k]["mac"])) for k in ks}
        for j in ks:
            r = lad[j]
            a = st.accurate(r)
            later = [i for i in ks if i > j and st._stable(lad[i])]
            f = any(_val(lad[i], key) < (1 - t) * _val(r, key) for i in later)
            drop = max((1 - _val(lad[i], key) / _val(r, key) for i in later), default=None)   # 가장 깊은 하강
            mm, mac = mm_mac[j]
            ok = r["outcome"] != "invalid_quadrature" and mac >= 0.9
            c["cells"] += 1
            c["flagged"] += f
            if f:
                flags.append((s_, j))
                c["flagged_min_drop"] = drop if c["flagged_min_drop"] is None else min(c["flagged_min_drop"], drop)
            if a and drop is not None:
                c["accurate_deepest_drop"] = max(c["accurate_deepest_drop"], drop)
            if a:
                c["accurate"] += 1
                c["accurate_testable"] += bool(later)
                c["accurate_flagged"] += f
            elif j == last:
                c["terminal_inaccurate"] += 1
                c["terminal_lower"] += ok and mm < j
            elif ok and mm > j:
                c["nonterminal_higher"] += 1
                c["nonterminal_higher_flagged"] += f
                if f:
                    h = c["higher_flagged_min_drop"]
                    c["higher_flagged_min_drop"] = drop if h is None else min(h, drop)
            elif ok and mm < j:
                c["nonterminal_lower"] += 1
                c["nonterminal_lower_flagged"] += f
            else:
                c["nonterminal_other"] += 1
                c["nonterminal_other_flagged"] += f
        lr = (lamref or {}).get(s_) or {m: r["Lam_ref"] for m, r in lad.items()}
        for rank, k in zip(ks, sorted(ks, key=lambda k_: lad[k_]["Lam"])):
            r = lad[k]
            mm, mac = mm_mac[k]
            members = (mm,) if (override and (s_, k) in override) else tuple(r.get("cluster") or (mm,))
            shape = r["outcome"] != "invalid_quadrature" and (mm == rank or rank in members)
            e = abs(r["Lam"] - lr[rank]) / lr[rank]
            if shape and mac >= 0.9 and e <= 0.05:
                c["reordered_accurate"] += 1
            elif shape and mac >= 0.9:
                c["reorder_fail"]["eigenvalue"] += 1          # 형상은 맞고 고유값이 허용오차 밖
            elif mac >= 0.9:
                c["reorder_fail"]["misaligned"] += 1          # 다른 모드에 깨끗이 섰다(순위가 어긋남)
            elif mac >= 0.5:
                c["reorder_fail"]["mixture"] += 1             # 모드 1–6 어느 것과도 MAC 0.9에 못 미치는 섞인 해
            else:
                c["reorder_fail"]["beyond_modes"] += 1        # 모드 1–6과 닮지 않았다 — 더 높은 모드
    c["flags"] = flags
    return c


def _sum(cs: list) -> dict:
    out = {}
    for c in cs:
        for k, v in c.items():
            if k == "flags":
                continue
            if k == "accurate_deepest_drop":
                out[k] = max(out.get(k, 0.0), v)
                continue
            if k in ("flagged_min_drop", "higher_flagged_min_drop"):
                if v is not None:
                    out[k] = v if out.get(k) is None else min(out[k], v)
                else:
                    out.setdefault(k, None)
                continue
            if isinstance(v, dict):
                out.setdefault(k, {})
                for k2, v2 in v.items():
                    out[k].setdefault(k2, 0)
                    out[k][k2] += v2
            else:
                out[k] = out.get(k, 0) + v
    return out


def _chains(d: str) -> dict:
    """참조를 읽지 않고 고른 사슬 — 끝까지 돈 프로토콜(양단 고정), 단계 5 선택을 전파한 근축퇴 단면, 모드 6 재풀이 검사를 더한
    L-브래킷 첫 통과(원좌표). 둘째는 단계 5의 Fourier 재풀이를 FEM 모드 1–8로 다시 채점한 값으로 덮는다."""
    from .run_p5_neural import e28_candidates, e28_near_candidates
    sel = json.load(open(os.path.join(d, st.E28_SELECTION), encoding="utf-8"))
    cc = {}
    for k in range(1, 7):
        cands = {p_: by_seed(_load(d, t)) for p_, t in e28_candidates(k).items()}
        for s_, p_ in sel["stages"][str(k)]["choice"].items():
            cc.setdefault(int(s_), {})[k] = cands[p_][int(s_)][k]
    first_cc = by_seed(_load(d, FIRST["(iii)"]))
    seln = json.load(open(os.path.join(d, st.E28_NEAR_SELECTION), encoding="utf-8"))
    near = by_seed(_load(d, FIRST["(v)"]))
    nr = {s_: {k: near[s_][k] for k in range(1, 5)} for s_ in near}
    for k in (5, 6):
        cands = {p_: by_seed(_load(d, t)) for p_, t in e28_near_candidates(k).items()}
        for s_, p_ in seln["stages"][str(k)]["choice"].items():
            nr[int(s_)][k] = cands[p_][int(s_)][k]
    ov = {}
    with open(os.path.join(d, "p5_exploit_e26e_e26_near_mc_s5.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if seln["stages"]["5"]["choice"][r["seed"]] == "ff":
                ov[(int(r["seed"]), 5)] = (int(r["resolve_mode"]), float(r["resolve_mac"]))
    lb = by_seed(_load(d, FIRST["(vi)"]))
    pick = st.lowest_lambda_pick({t: _load(d, t) for t in st.E26_RAW_PATH})["picked"]
    re6 = {t: by_seed(_load(d, t)) for t in st.E26_RAW_PATH}
    lbc = {s_: {**{k: lb[s_][k] for k in range(1, 6)}, 6: re6[pick[s_]][s_][6]} for s_ in lb}
    ref = lambda seeds: {s_: {m: r["Lam_ref"] for m, r in seeds[s_].items()} for s_ in seeds}
    return {"(iii) end-to-end protocol": (cc, ref(first_cc), None),
            "(v) stage-5 selection propagated": (nr, ref(near), ov),
            "(vi) re-solve test at mode 6": (lbc, ref(lb), None)}


def order_and_reorder(d: str = DATA_DIR, t: float = ORDER_T) -> dict:
    v2 = {(r["seed"], r["mode"]): r for r in _load(d, ORIGINAL_V2)}
    e7 = {(r["seed"], r["mode"]): r for r in _load(d, ORIGINAL["(i)"])}
    if sorted(v2) != sorted(e7) or any(v2[k]["Lam"] != e7[k]["Lam"] or v2[k]["outcome"] != e7[k]["outcome"]
                                       or v2[k]["matched_mode"] != e7[k]["matched_mode"] for k in v2):
        raise ValueError("E7이 v2의 정확 arm을 재현하지 않는다 — 기준 구조 원 설정의 사다리로 쓸 수 없다")
    out = {"t": t, "baseline_original_ladder": "E7 re-measurement (e7_ladder_a), which reproduces v2 bitwise",
           "e7_reproduces_v2": True,
           "e7_max_mac_difference": float(max(abs(v2[k]["mac"] - e7[k]["mac"]) for k in v2))}
    for group, lads in (("original", ORIGINAL), ("first_pass", FIRST)):
        res = {}
        for name, spec in lads.items():
            seeds = by_seed(_load(d, spec))
            c = order_check(seeds, t)
            ct = order_check(seeds, t, key="top")
            c["flags_same_with_top"] = c["flags"] == ct["flags"]
            c["flags_top"] = len(ct["flags"])
            res[name] = c
        tot = _sum(list(res.values()))
        tot["flags_same_with_top"] = int(sum(c["flags_same_with_top"] for c in res.values()))
        for c in res.values():
            c["flags"] = len(c["flags"])
        out[group] = {"ladders": res, "total": tot}
    ch = {}
    for name, (seeds, lr, ov) in _chains(d).items():
        c = order_check(seeds, t, lamref=lr, override=ov)
        c["flags"] = len(c["flags"])
        ch[name] = c
    out["chains"] = ch
    return out


# ---------------------------------------------------------------- 4. Table S16 재정의

def holds_modes(lad: dict, k: int, mac_min: float = 0.9) -> bool:
    """단계 1..k−1의 짝 모드가 순서와 관계없이 {1, …, k−1}이고 모두 MAC ≥ `mac_min`이며 하한 위반이 아닌가."""
    return (sorted(int(lad[j]["matched_mode"]) for j in range(1, k)) == list(range(1, k))
            and all(lad[j]["outcome"] != "invalid_quadrature" and lad[j]["mac"] >= mac_min for j in range(1, k)))


def span_error_by_identification(d: str = DATA_DIR) -> dict:
    """`p5_exploit_span_error.csv`의 δ²를 "앞 단계들이 참조 모드 1..k−1을 담았다"로 나눠 요약한다 — 단계 1..k−1의 짝 모드가
    순서와 관계없이 {1, …, k−1}이고 모두 MAC ≥ 0.9이며 하한 위반이 아니다. δ²는 스팬의 양이므로 순서를 묻지 않는다(단계 3·4가
    모드 4·3을 담은 시드의 단계 5는 맞다). 그 기준과 δ² > 10⁻²가 같은 시드-단계를 가르는지도 센다."""
    rows = list(csv.DictReader(open(os.path.join(d, "p5_exploit_span_error.csv"), encoding="utf-8")))
    out = {}
    for name, tag in S16_RUNS.items():
        recs = by_seed(st.load(d, tag))
        right, wrong = [], []
        cross = {"right_above_1e-2": 0, "wrong_below_1e-2": 0}
        for r in rows:
            if r["tag"] != tag:
                continue
            s_, k, eta2 = int(r["seed"]), int(r["stage"]), float(r["eta2"])
            ok = holds_modes(recs[s_], k)
            (right if ok else wrong).append((k, eta2, float(r["bound"]), float(r["c_eta2"]), s_))
            cross["right_above_1e-2"] += ok and eta2 > 1e-2
            cross["wrong_below_1e-2"] += (not ok) and eta2 <= 1e-2
        er = np.array([x[1] for x in right])
        ew = np.array([x[1] for x in wrong])
        worst = max(right, key=lambda x: x[1])
        out[name] = {"tag": tag, "n": len(right) + len(wrong), "right_n": len(right),
                     "right_median": float(np.median(er)), "right_min": float(er.min()), "right_max": float(er.max()),
                     "right_max_at": {"seed": worst[4], "stage": worst[0]},
                     "right_c_eta2_max": float(max(x[3] for x in right)),
                     "wrong_n": len(wrong), "wrong_by_stage": {str(k): sum(1 for x in wrong if x[0] == k) for k in range(2, 7)},
                     "wrong_eta2_range": [float(ew.min()), float(ew.max())] if len(ew) else None,
                     **cross, "bound_median": float(np.median([float(r["bound"]) for r in rows if r["tag"] == tag])),
                     "bound_violated": int(sum(float(r["eta2"]) > float(r["bound"]) * (1 + 1e-12) for r in rows
                                               if r["tag"] == tag))}
    return out


# ---------------------------------------------------------------- 5. 순서 검사 문턱의 민감도(r5.3 검토, 2026-11-08)

THRESHOLDS = (0.0, 0.01, 0.02, 0.03, 0.05)
OUT_THRESHOLD = "p5_posthoc_threshold.json"


def threshold_counts(seeds: dict, t: float, last_reported: int = 6) -> dict:
    """seeds: {시드: {단계: 기록}}. 보고하는 단계 1..`last_reported`만 센다. 단계 j는 뒤의 단계 i > j(덧붙인 단계 포함) 가운데
    사다리를 통과한 것의 감사 Λ가 (1 − t)Λ_j 아래면 울린다(`order_check`와 같은 규칙). 사슬은 고정한 채 t만 바꾸므로 검출만
    본다 — t가 달랐다면 2회차와 사슬도 달랐다."""
    c = {"inaccurate": 0, "inaccurate_flagged": 0, "accurate": 0, "accurate_testable": 0, "accurate_flagged": 0,
         "accurate_deepest_drop": 0.0}
    for s_, lad in sorted(seeds.items()):
        ks = sorted(lad)
        for j in (k for k in ks if k <= last_reported):
            r = lad[j]
            later = [i for i in ks if i > j and st._stable(lad[i])]
            f = any(lad[i]["Lam"] < (1 - t) * r["Lam"] for i in later)
            if st.accurate(r):
                c["accurate"] += 1
                c["accurate_testable"] += bool(later)
                c["accurate_flagged"] += f
                if later:
                    c["accurate_deepest_drop"] = max(c["accurate_deepest_drop"],
                                                     max(1 - lad[i]["Lam"] / r["Lam"] for i in later))
            else:
                c["inaccurate"] += 1
                c["inaccurate_flagged"] += f
    return c


def _staged_chains(d: str) -> dict:
    """단계적 배분의 사슬(단계 1–7) — E30(양단 고정·근축퇴 단면)의 1회차와 최종, E31(보류 두 구조)의 1회차(= 최종)와 첫 통과,
    그리고 같은 예산의 고른 일정(B3, 단계 1–6)."""
    from .run_p5_neural import B3_TAG, E31_FP_TAGS
    out = {}
    for s in ("cc", "nr", "cc07", "lb04"):
        c = st._e30_chains(d, s)
        out[f"{s} round 1"] = c["round1"]
        if s in ("cc", "nr"):
            out[f"{s} final"] = c["final"]
    for s in ("cc07", "lb04"):
        out[f"{s} first pass"] = by_seed(st.load(d, E31_FP_TAGS[s]))
    out["b3 uniform schedule"] = by_seed(st.load(d, B3_TAG))
    return out


def threshold_sensitivity(d: str = DATA_DIR, ts=THRESHOLDS) -> dict:
    """원 설정·첫 통과의 사다리, 프로토콜 사슬(끝까지 돈 프로토콜, 단계 5 선택, 모드 6 재풀이 검사), 단계적 배분의 사슬에 문턱
    t만 바꿔 순서 검사를 다시 적용한다. 칸마다 울린 부정확 단계 / 부정확 단계, 울린 정확 단계 / 검사할 수 있는 정확 단계."""
    groups = {"original": {n: by_seed(_load(d, spec)) for n, spec in ORIGINAL.items()},
              "first_pass": {n: by_seed(_load(d, spec)) for n, spec in FIRST.items()},
              "protocol_chains": {n: seeds for n, (seeds, _, _) in _chains(d).items()},
              "staged_allocation": _staged_chains(d)}
    out = {}
    for g, lads in groups.items():
        res = {n: {f"{t:.2f}": threshold_counts(seeds, t) for t in ts} for n, seeds in lads.items()}
        tot = {}
        for t in ts:
            cs = [res[n][f"{t:.2f}"] for n in res]
            tot[f"{t:.2f}"] = {k: (max(c[k] for c in cs) if k == "accurate_deepest_drop" else sum(c[k] for c in cs))
                               for k in cs[0]}
        out[g] = {"ladders": res, "total": tot}
    return out


def threshold_main(d: str = DATA_DIR) -> dict:
    from . import manifest
    out = {"role": "post hoc threshold sensitivity of the order check (r5.3 review of 2026-11-08); not judgments",
           "thresholds": list(THRESHOLDS),
           "rule": "stage j <= 6 is flagged when a later ladder-stable stage of the same seed has an audit eigenvalue "
                   "below (1 - t) times its own; the chains are held fixed, so only detection is read",
           "groups": threshold_sensitivity(d)}
    with open(os.path.join(d, OUT_THRESHOLD), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True,
                  default=lambda v: v.item() if hasattr(v, "item") else str(v))
        f.write("\n")
    manifest.write_json(os.path.join(d, f"manifest_{OUT_THRESHOLD}"), manifest.build({
        "driver": "p5_posthoc.threshold_main", "reads": "p5_neural_*_records.jsonl and the E28/E30/E31 selections",
        "thresholds": list(THRESHOLDS), "output": OUT_THRESHOLD, "launch": manifest.launch_provenance()}))
    return out


# ---------------------------------------------------------------- 6. 단계마다 가장 깊은 하강(r6.2 검토, 2026-11-10)
# 순서 검사가 읽는 양 1 − Λ_i/Λ_j를 단계마다 남긴다(문턱 민감도의 표가 세는 바로 그 값). 원고 그림의 자료다. 판정이 아니다.
OUT_DROPS = "p5_posthoc_order_drops.csv"


def drop_rows(group: str, ladder: str, seeds: dict, last_reported: int = 6) -> list:
    """seeds: {시드: {단계: 기록}}. 보고하는 단계 j = 1..`last_reported`마다, 같은 시드의 뒤 단계 i > j(덧붙인 단계 포함) 가운데
    사다리를 통과한 것의 가장 깊은 하강 1 − Λ_i/Λ_j(감사 Λ)와 그 i. 뒤에 안정 단계가 없으면 하강은 빈칸이다. 부류는
    `order_check`의 것(정확·더 높은 모드·더 낮은 모드·그 밖)이고, `same_cluster`는 j와 i가 같은 퇴화 군집에 짝지어졌는지다."""
    rows = []
    for s_, lad in sorted(seeds.items()):
        ks = sorted(lad)
        for j in (k for k in ks if k <= last_reported):
            r = lad[j]
            later = [i for i in ks if i > j and st._stable(lad[i])]
            by = max(later, key=lambda i: 1 - lad[i]["Lam"] / r["Lam"]) if later else None
            ok = r["outcome"] != "invalid_quadrature" and r["mac"] >= 0.9
            mm = r["matched_mode"]
            cls = ("accurate" if st.accurate(r) else "higher" if ok and mm > j else "lower" if ok and mm < j
                   else "other")
            cl_j, cl_i = tuple(r.get("cluster") or ()), tuple(lad[by].get("cluster") or ()) if by else ()
            rows.append({"group": group, "ladder": ladder, "seed": int(s_), "stage": int(j), "class": cls,
                         "matched_mode": mm, "mac": float(r["mac"]), "testable": bool(later),
                         "drop": "" if by is None else float(1 - lad[by]["Lam"] / r["Lam"]),
                         "by_stage": "" if by is None else int(by),
                         "same_cluster": bool(by is not None and len(cl_j) > 1 and cl_j == cl_i)})
    return rows


def order_drops(d: str = DATA_DIR) -> list:
    """원 설정·첫 통과(정규화 T-브래킷 대조를 뺀 여덟 구조)·단계적 배분의 사슬마다 `drop_rows`."""
    rows = []
    for name, spec in ORIGINAL.items():
        rows += drop_rows("original", name, by_seed(_load(d, spec)))
    for name, spec in FIRST.items():
        if name != "(viii) normalized":
            rows += drop_rows("first_pass", name, by_seed(_load(d, spec)))
    for name, seeds in _staged_chains(d).items():
        rows += drop_rows("staged_allocation", name, seeds)
    return rows


def order_drops_main(d: str = DATA_DIR) -> dict:
    from . import manifest
    rows = order_drops(d)
    manifest.write_csv(os.path.join(d, OUT_DROPS), rows)
    manifest.write_json(os.path.join(d, f"manifest_{OUT_DROPS.replace('.csv', '.json')}"), manifest.build({
        "driver": "p5_posthoc.order_drops_main", "reads": "p5_neural_*_records.jsonl and the E30/E31 selections",
        "output": OUT_DROPS, "rows": len(rows), "launch": manifest.launch_provenance(),
        "role": "post hoc (r6.2 review, 2026-11-10): for every reported stage j <= 6 of the original settings, the eight "
                "first passes, and the chains of the staged allocation, the deepest drop 1 - Lambda_i/Lambda_j over the "
                "later ladder-stable stages i of the same seed, the quantity that the order check compares with t; "
                "not judgments"}))
    return {"rows": len(rows), "output": OUT_DROPS}


# ---------------------------------------------------------------- 7. 재현성(r9.10 메모 C62, r9.11 재점검, 2026-12-22)
# 본문 2.3절과 보충 Note S6·표 S21의 수다. 사후 집계이고 판정이 아니다. 두 갈래를 나누어 센다.
#
# (가) 같은 실행을 다시 띄운 것(`reruns`) — 학습 설정과 저장 함수, 프로세스 안의 순서가 같다. 고유값이 비트까지 같다. 순서만 다르면 반올림
#     수준의 차이가 학습에서 커진다: 초기 구성은 정확 판정까지 많이 바뀐다(`order_change`).
# (나) 재표본 구성을 다른 꼴로 되풀이한 것(`repeat_differences`) — 단계적 배분 1회차의 원좌표 경로는 재표본 구성과 초기 망·표본·
#     설정이 같지만, 여섯 단계를 한 프로세스에서 이어 풀지 않고 단계마다 저장된 망에서 따로 풀었고, 앙상블의 다른 시드가 다른 저장
#     단계를 쥘 수 있었다. 비트까지 같지는 않다. 앞 단계를 모두 이 경로에서 고른 시드만 견준다. 노드가 원 실행과 다른 단계도 있다.
#     허용 폭 1.5 × 10⁻²는 자료를 본 뒤 정한 서술용 경계다.
#
# 노드 자체는 값을 바꾸지 않는다: (가)의 단일 단계 20개와, 사영·저장 규칙만 다른 실행이 두 노드에서 돈 단계 1(`stage1_on_both_nodes`).
REPEAT_TOL = 1.5e-2
REPEAT_PATH = "first"
OUT_REPEAT = "p5_posthoc_repeat.json"
# manifest에는 노드 이름 대신 커널 판이 있다. dgx01은 2026-09-12 19:19 KST 정전 뒤 재부팅에서 1021 → 1026으로 올라갔고 dgx02는 줄곧
# 1021이다(두 노드의 재부팅 기록). 그 뒤의 실행만 커널로 노드를 가린다(E28·E30·E31 스케줄러 로그의 노드 이름과 96개 작업에서 모두 맞음).
NODE_OF_KERNEL = {"6.17.0-1026-nvidia": "dgx01", "6.17.0-1021-nvidia": "dgx02"}
KERNEL_NAMES_NODE_FROM = "2026-09-12T10:19"


def _run_manifest(d: str, tag: str) -> dict:
    with open(os.path.join(d, f"manifest_p5_neural_{tag}.json"), encoding="utf-8") as f:
        return json.load(f)


def _node(m: dict, arm: str | None = None, cond: str | None = None) -> str:
    """실행이 돈 노드. arm을 두 노드에 나눈 실행(본실험 v2)은 manifest의 `nodes`에 arm/조건별로 적혀 있다. 그 밖에는 커널로 읽고,
    두 노드의 커널이 같던 때의 실행은 거부한다."""
    if m.get("nodes") and arm:
        return next(n for n, arms in m["nodes"].items() if f"{arm}/{cond}" in arms)
    if m.get("nodes") or m["timestamp_utc"] < KERNEL_NAMES_NODE_FROM:
        raise ValueError(f"커널로 노드를 가릴 수 없는 실행이다: {m.get('tag')}, {m['timestamp_utc'][:16]}")
    return NODE_OF_KERNEL[m["platform"].split()[1]]


def repeat_rows(name: str, original: dict, repeat: dict, choice: dict, stages=range(2, 7), same_node: dict | None = None) -> list:
    """original: {시드: {단계: 기록}}(재표본 구성), repeat: {단계: {시드: 기록}}(1회차 원좌표 경로), choice: {단계: {시드: 고른
    경로}}, same_node: {단계: 원 실행과 같은 노드인가}. 단계 k는 1..k−1에서 모두 원좌표 경로를 고른 시드만 견준다. `rel`은 원래
    감사 Λ에 대한 상대 차, `others_changed`는 그 실행에서 앞 단계 하나라도 다른 경로에서 온 시드의 수다."""
    rows = []
    for k in stages:
        kept = [s_ for s_ in sorted(repeat[k]) if all(choice[j][s_] == REPEAT_PATH for j in range(1, k))]
        for s_ in kept:
            r, o = repeat[k][s_], original[s_][k]
            rows.append({"structure": name, "stage": int(k), "seed": int(s_), "Lam_original": float(o["Lam"]),
                         "Lam_repeat": float(r["Lam"]), "rel": abs(r["Lam"] - o["Lam"]) / abs(o["Lam"]),
                         "accurate_original": bool(st.accurate(o)), "accurate_repeat": bool(st.accurate(r)),
                         "same_node": None if same_node is None else bool(same_node[k]),
                         "others_changed": len(repeat[k]) - len(kept)})
    return rows


def repeat_counts(rows: list, tol: float = REPEAT_TOL) -> dict:
    """견준 칸, `tol` 안의 칸과 그 최댓값, 벗어난 칸(목록)과 그 가운데 정확·부정확이 바뀐 칸, 두 실행의 정확 칸 수, 원 실행과 같은
    노드·다른 노드로 나눈 수."""
    inside = [r for r in rows if r["rel"] <= tol]
    out = sorted((r for r in rows if r["rel"] > tol), key=lambda r: (r["structure"], r["stage"], r["seed"]))

    def part(flag):
        q = [r for r in rows if r["same_node"] is flag]
        return {"compared": len(q), "beyond": sum(r["rel"] > tol for r in q), "largest": max((r["rel"] for r in q), default=0.0)}
    return {"compared": len(rows), "within": len(inside), "largest_within": max((r["rel"] for r in inside), default=0.0),
            "beyond": len(out), "exceptions": out,
            "beyond_reclassified": sum(r["accurate_original"] != r["accurate_repeat"] for r in out),
            "within_reclassified": sum(r["accurate_original"] != r["accurate_repeat"] for r in inside),
            "accurate_original": sum(r["accurate_original"] for r in rows),
            "accurate_repeat": sum(r["accurate_repeat"] for r in rows),
            "same_node": part(True), "other_node": part(False)}


def _repeat_runs(rows: list) -> list:
    """되풀이한 실행(구조·단계)마다 견준 칸, 비트까지 같은 칸, 최대 상대 차, 노드, 저장 함수가 달라진 다른 시드의 수."""
    by = {}
    for r in rows:
        by.setdefault((r["structure"], r["stage"]), []).append(r)
    return [{"structure": s_, "stage": k, "compared": len(q), "bitwise": sum(r["rel"] == 0.0 for r in q),
             "largest": max(r["rel"] for r in q), "same_node": q[0]["same_node"], "others_changed": q[0]["others_changed"]}
            for (s_, k), q in by.items()]


def repeat_differences(d: str = DATA_DIR, tol: float = REPEAT_TOL) -> dict:
    """양단 고정 블록(cc)·근축퇴 단면(nr)·보류 블록(cc07)·보류 L-브래킷(lb04)에서 재표본 구성과 1회차 원좌표 경로의 단계 2–6."""
    from . import run_p5_neural as run
    base = {"cc": FIRST["(iii)"], "nr": FIRST["(v)"], **{s: run.E31_FP_TAGS[s] for s in ("cc07", "lb04")}}
    rows = []
    for s, tag in base.items():
        with open(os.path.join(d, run.e30_selection_name(s, 1)), encoding="utf-8") as f:
            stages = json.load(f)["stages"]
        choice = {int(k): {int(a): p_ for a, p_ in v["choice"].items()} for k, v in stages.items()}
        tags = {k: run.e30_tag(s, 1, k, REPEAT_PATH) for k in range(2, 7)}
        again = {k: {int(r["seed"]): r for r in _load(d, t) if int(r["mode"]) == k} for k, t in tags.items()}
        here = _node(_run_manifest(d, tag))
        rows += repeat_rows(s, by_seed(_load(d, tag)), again, choice,
                            same_node={k: _node(_run_manifest(d, t)) == here for k, t in tags.items()})
    return {"tolerance": tol, "total": repeat_counts(rows, tol), "runs": _repeat_runs(rows),
            "structures": {s: repeat_counts([r for r in rows if r["structure"] == s], tol) for s in base}}


# 다시 띄운 실행 — (갈래, 원 실행, 다시 띄운 실행, arm, 조건, 단계). 단계가 None이면 여섯 단계 전체다. 학습 설정이 같은 실행 쌍을
# manifest 264개에서 모두 찾은 것이다. 프로세스 안의 순서까지 같은 쌍은 모두 비트까지 같았고, 순서만 다른 쌍(E5)은 `order_change`에서 따로
# 센다(2026-12-22). 중단된 첫 발행은 곁가지 기록만 있어 `p5_rerun_*_launch1_records.jsonl`로 보관한다
# (출처 `manifest_p5_rerun_launch1.json`).
RERUNS = (
    ("complete", "v2", "e7_ladder_a", "diagonal", "resampled", None),
    ("complete", "v2", "e7_ladder_a", "exact", "resampled", None),
    ("complete", "v2", "e7_ladder_b", "qr", "resampled", None),
    ("complete", "v2", "e7_ladder_b", "exact", "fixed_audit", None),
    ("complete", "v2", "e6_budget_ladder", "qr", "resampled", None),
    ("complete", "v2", "e9_gram", "diagonal", "resampled", None),
    ("complete", "v2", "e14base", "diagonal", "resampled", None),
    ("complete", "e13a_thick", "e14a", "diagonal", "resampled", None),
    ("complete", "e13b_clamped2", "e14b", "diagonal", "resampled", None),
    ("interrupted", None, "e28_cc_s1_long", "exact", "mc", 1),
    ("interrupted", None, "e21lb_exact_norm", "exact", "resampled", 1),
    ("single_stage", "e30_cc_r1_s3_first", "e30_cc_r2_s3_first", "exact", "mc", 3),
    ("single_stage", "e30_cc_r1_s3_norm", "e30_cc_r2_s3_norm", "exact", "mc", 3),
    ("single_stage", "e30_nr_r1_s5_first", "e30_nr_r2_s5_first", "exact", "mc", 5),
    ("single_stage", "e30_nr_r1_s5_norm", "e30_nr_r2_s5_norm", "exact", "mc", 5),
)
RERUN_LAUNCH1 = "manifest_p5_rerun_launch1.json"
# 사영이나 저장 규칙만 다른 실행이 두 노드에서 돈 일곱 설정(dgx01, dgx02). 단계 1은 저장 함수가 없어 그 차이와 무관하다. 노드는 실행 기록
# 문서와 대기열 로그의 이름으로도 확인했다. `e2_qr`·`e2_diagonal`은 둘 다 dgx01이라(커널만 다르다) 넣지 않는다.
BOTH_NODES = (("e14base", "e6_budget_ladder"), ("e15r", "e15b"), ("e33_thick_orth_mc", "e26_thick_mc"), ("e16sq_exact", "e16sq_diag"),
              ("e18_diag", "e18_exact"), ("e22bi_exact", "e22bi_diag"), ("e26_bi_mc", "e33_bi_orth_mc"))
_TRAIN_KEYS = ("geometry", "bc", "input_scaling", "mc_points", "mc_resample_every", "resample_every", "train_grid", "fixed_train_grid",
               "family_axes", "lr_milestones", "fourier", "solver", "iters", "architecture", "n_seeds", "init_seed_offset",
               "traction_weight", "sector")
_TRAIN_DEFAULTS = {"bc": "clamped_x0", "input_scaling": "raw", "solver": "rayleigh", "init_seed_offset": 0, "traction_weight": 1.0,
                   "storage": "raw"}


def training_settings(m: dict, stored: bool = True) -> dict:
    """manifest에서 학습에 관여하는 설정만 — 감사·사다리·기록 설정은 뺀다. 뒤에 생긴 열이 없는 옛 manifest는 기본값으로 읽는다.
    `stored`이면 저장 규칙과 저장 단계의 출처(시드마다 어느 실행의 망인가)도 넣는다."""
    keys = _TRAIN_KEYS + (("storage", "stage_from") if stored else ())
    return {k: _TRAIN_DEFAULTS.get(k) if m.get(k) is None else m[k] for k in keys}


def rerun_counts(first: dict, again: dict) -> dict:
    """{(시드, 단계): 기록} 두 벌 — 칸, Λ가 비트까지 같은 칸, 분류와 짝 모드가 같은 칸, Λ의 최대 상대 차, MAC의 최대 차."""
    if set(first) != set(again):
        raise ValueError(f"두 실행의 칸이 다르다: {len(first)}, {len(again)}, 공통 {len(set(first) & set(again))}")
    pairs = [(first[c], again[c]) for c in sorted(first)]
    return {"cells": len(pairs), "bitwise": sum(a["Lam"] == b["Lam"] for a, b in pairs),
            "same_outcome": sum((a["outcome"], a["matched_mode"]) == (b["outcome"], b["matched_mode"]) for a, b in pairs),
            "largest": max(abs(a["Lam"] - b["Lam"]) / abs(a["Lam"]) for a, b in pairs),
            "largest_mac": max(abs(a["mac"] - b["mac"]) for a, b in pairs)}


def _cells(recs, stage: int | None = None) -> dict:
    return {(int(r["seed"]), int(r["mode"])): r for r in recs if stage is None or int(r["mode"]) == stage}


def reruns(d: str = DATA_DIR) -> dict:
    """`RERUNS`의 쌍마다 `rerun_counts`와 두 노드. 학습 설정이 다르면 거부한다."""
    with open(os.path.join(d, RERUN_LAUNCH1), encoding="utf-8") as f:
        launch1 = json.load(f)["launches"]
    rows = []
    for kind, a, b, arm, cond, stage in RERUNS:
        mb = _run_manifest(d, b)
        if a is None:
            with open(os.path.join(d, launch1[b]["file"]), encoding="utf-8") as f:
                first = _cells(map(json.loads, f), stage)
            node = launch1[b]["node"]
        else:
            ma = _run_manifest(d, a)
            if training_settings(ma) != training_settings(mb):
                raise ValueError(f"학습 설정이 다르다: {a}, {b}")
            first, node = _cells(_load(d, (a, arm, cond)), stage), _node(ma, arm, cond)
        rows.append({"kind": kind, "first": a or f"{b} (launch 1)", "again": b, "arm": arm, "condition": cond, "stage": stage,
                     "node_first": node, "node_again": _node(mb), **rerun_counts(first, _cells(_load(d, (b, arm, cond)), stage))})

    def total(q):
        return {**{k: sum(r[k] for r in q) for k in ("cells", "bitwise", "same_outcome")},
                "other_node": sum(r["cells"] for r in q if r["node_first"] != r["node_again"]),
                "largest": max(r["largest"] for r in q), "largest_mac": max(r["largest_mac"] for r in q)}
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    return {"total": total(rows), "kinds": {k: total([r for r in rows if r["kind"] == k]) for k in kinds}, "pairs": rows}


def stage1_on_both_nodes(d: str = DATA_DIR) -> dict:
    """`BOTH_NODES`의 쌍마다 단계 1의 고유값이 두 노드에서 비트까지 같은 시드의 수. 노드가 같거나 단계 1의 학습 설정이 다르면 거부한다."""
    rows = []
    for a, b in BOTH_NODES:
        ma, mb = _run_manifest(d, a), _run_manifest(d, b)
        if (_node(ma), _node(mb)) != ("dgx01", "dgx02") or training_settings(ma, stored=False) != training_settings(mb, stored=False):
            raise ValueError(f"두 노드에서 돈 같은 설정이 아니다: {a}, {b}")
        c = rerun_counts(_cells(_load(d, a), 1), _cells(_load(d, b), 1))
        rows.append({"dgx01": a, "dgx02": b, "cells": c["cells"], "bitwise": c["bitwise"], "largest": c["largest"]})
    return {"settings": len(rows), "cells": sum(r["cells"] for r in rows), "bitwise": sum(r["bitwise"] for r in rows), "pairs": rows}


def _on_rung(r: dict, i: int, lam1: float) -> dict:
    """기록 r의 고유값을 사다리의 i번째 격자 값으로 바꾸어 다시 채점할 수 있게 한다. 형상(짝 모드·MAC)은 감사 격자의 것이다."""
    lam = r["lam_ladder"][i]
    bad = lam < lam1 * (1 - 1e-6)
    out = "invalid_quadrature" if bad else "spurious" if r["outcome"] == "invalid_quadrature" else r["outcome"]
    return {**r, "Lam": lam, "e_lam": abs(lam - r["Lam_ref"]) / r["Lam_ref"], "outcome": out}


def order_change(d: str = DATA_DIR, tol: float = REPEAT_TOL, grid=(80, 40, 30)) -> dict:
    """프로세스 안의 순서만 다른 두 실행 — 기준 상자 초기 구성의 정확 사영을 둘째로 학습한 E7-a(본실험과 비트까지 같음)와 따로 학습한 E5.
    감사 격자가 달라, 두 사다리에 모두 있는 격자의 고유값으로 다시 채점해 견준다."""
    from . import run_p5_neural as run
    second, alone = "e7_ladder_a", "e5_train_res"
    ms, ma = _run_manifest(d, second), _run_manifest(d, alone)
    if training_settings(ms) != training_settings(ma):
        raise ValueError("두 실행의 학습 설정이 다르다")
    i = [(tuple(ms["audit_grid"]),) + tuple(run.E6_LADDER), (tuple(ma["audit_grid"]),) + tuple(run.E5_LADDER)]
    i = [rungs.index(tuple(grid)) for rungs in i]
    a, b = (_cells(_load(d, (t, "exact", "resampled"))) for t in (second, alone))
    first = _cells(_load(d, (second, "diagonal", "resampled")), 1)       # 같은 프로세스의 첫째 arm
    lam1 = a[(0, 1)]["Lam_ref"]
    pairs = [(_on_rung(a[c], i[0], lam1), _on_rung(b[c], i[1], lam1)) for c in sorted(a)]
    return {"second": second, "alone": alone, "grid": list(grid), "cells": len(pairs),
            "changed": sum(st.accurate(x) != st.accurate(y) for x, y in pairs),
            "accurate_second": sum(st.accurate(x) for x, _ in pairs), "accurate_alone": sum(st.accurate(y) for _, y in pairs),
            "within": sum(abs(x["Lam"] - y["Lam"]) / abs(x["Lam"]) <= tol for x, y in pairs),
            "same_training_quotient": sum(a[c]["Lam_train"] == b[c]["Lam_train"] for c in a),
            "stage1_same_as_first_arm": sum(b[c]["Lam_train"] == first[c]["Lam_train"] for c in first),
            "changed_by_the_common_grid": sum(st.accurate(q[c]) != st.accurate(_on_rung(q[c], j, lam1)) for q, j in ((a, i[0]), (b, i[1])) for c in q)}


def repeat_main(d: str = DATA_DIR) -> dict:
    from . import manifest
    out = {"role": "post hoc (r9.10 and r9.11, 2026-12-22); not judgments. total, runs, structures: relative differences of audit eigenvalues "
                   "between the resampled configuration and the raw-coordinate path of the first round of the staged allocation, stages 2-6, "
                   "for the seeds whose earlier stages all came from that path. reruns: runs launched again with unchanged training settings and "
                   "order of computation. order_change: the initial configuration on (i) with only the order within the process changed. "
                   "stage1_on_both_nodes: stage 1 of runs that differ only in the projection or the storage rule, one on each node",
           **repeat_differences(d), "reruns": reruns(d), "stage1_on_both_nodes": stage1_on_both_nodes(d), "order_change": order_change(d)}
    with open(os.path.join(d, OUT_REPEAT), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    manifest.write_json(os.path.join(d, f"manifest_{OUT_REPEAT}"), manifest.build({
        "driver": "p5_posthoc.repeat_main", "reads": "p5_neural_*_records.jsonl and manifests, the E30/E31 first-round selections, and "
        "p5_rerun_*_launch1_records.jsonl", "tolerance": REPEAT_TOL, "output": OUT_REPEAT, "launch": manifest.launch_provenance()}))
    return out


# ---------------------------------------------------------------- 8. 추가 L-bracket 세 형상과 보류 형상 둘의 참조(보충 Note S10, r9.13·r9.14, 2026-12-23)
# 표 S30·S31의 수다. FEM 참조는 E36 사전규정(2026-12-07)과 함께 만든 파일 그대로이고, 여기서는 읽어 요약한다. 새로 푸는 것은 반사 패리티와
# 형상 선정 탐색뿐이다(신경망 자료 아님). 참조 파일의 worst_shape_cert·worst_extrapolation_residual은 요청 모드 1–6만 본 값이다. 경쟁 모드
# (7–9)도 채점에 쓰이므로 그 위 모드의 극값을 따로 낸다.
OUT_ADDITIONAL = "p5_posthoc_additional_references.json"
ADDITIONAL_SECTORS = {"lb045": "-+-+---++-", "lb055h12": "-+-+--+-+-", "lb060h12": "-+-+--+-+-"}      # E36 사전규정 §2의 표
E36_SWEEP = {"a": tuple(round(0.30 + 0.05 * i, 2) for i in range(11)), "h": (0.08, 0.10, 0.12), "level": (40, 8, 4), "within": 0.25}
# 보류 형상 둘(r9.14에서 표 S30·S31에 더함). 참조는 E31 사전규정(2026-11-03)과 함께 만든 파일이고, 계열은 E35 사전규정의 표다. 블록은 계열을
# 나눠 푼 적이 없어 계열이 없다. 값은 (순차·공동·SF 실행의 태그)다.
OUT_HELD_OUT = "p5_posthoc_held_out_references.json"
HELD_OUT = {"lb04": {"sequential": "e31_lb04_fp", "joint": "e37_lb04_joint", "sector": "e36_lb04_m1"}, "cc07": {"sequential": "e31_cc07_fp"}}
HELD_OUT_SECTORS = {"lb04": "-+-+--+-+-"}
HELD_OUT_AUDIT_GRIDS = {"lb04": tuple((n, 12, 12) for n in (24, 30, 36, 42)), "cc07": ((30, 15, 12),)}      # E31 사전규정 §3.1의 후보


def reference_extremes(ref: dict, n_requested: int = 6) -> dict:
    """참조 파일 하나에서 외삽 증분의 최대와 단계 사이 형상 일치의 최소(요청 모드와 그 위 모드를 나누어, 모드 번호와 함께), 가장 좁은 간격."""
    m = {int(r["mode"]): r for r in ref["modes"]}
    parts = {"requested": range(1, n_requested + 1), "above": range(n_requested + 1, len(m) + 1)}

    def at(key, pick):
        best = {p: pick(js, key=lambda j: m[j][key]) for p, js in parts.items()}
        return {p: {"value": m[j][key], "mode": j} for p, j in best.items()}

    i = min(range(len(ref["gaps"])), key=lambda k: ref["gaps"][k])
    return {"dof": list(ref["dof_per_level"]), "increment": at("increment", max), "shape_cert": at("shape_cert", min),
            "gap": {"value": ref["gaps"][i], "modes": [i + 1, i + 2]}}


def identification(recs, sectors: str) -> dict:
    """참조 모드 전부와의 MAC(`mac_ref`)으로 본 판별 — 출력 수, 가장 약한 최적 일치, 맞은 모드별 수, 패리티 부호가 맞은 모드와 다른 출력 수."""
    matched = {}
    for r in recs:
        matched[int(r["best_ref_mode"])] = matched.get(int(r["best_ref_mode"]), 0) + 1
    return {"outputs": len(recs), "lowest_mac": min(max(r["mac_ref"]) for r in recs), "matched": dict(sorted(matched.items())),
            "parity_against_the_mode": sum((r["parity"] > 0) != (sectors[int(r["best_ref_mode"]) - 1] == "+") for r in recs)}


def reference_column(ref: dict, man: dict) -> dict:
    """표 S30의 한 열 — 참조 파일과 그 형상을 푼 실행들의 manifest(감사 격자와 채점에 쓴 참조 단계가 모두 같아야 한다)."""
    audit = {tuple(m["audit_grid"]) for m in man.values()}
    if len(audit) != 1 or any(m["reference_level"] != ref["ladder"][-1] for m in man.values()):
        raise ValueError(f"감사 격자나 채점에 쓴 참조 단계가 실행마다 다르다: {sorted(audit)}")
    return {"arm": ref["geometry"].get("a"), "thickness": ref["geometry"]["h"], **reference_extremes(ref),
            "monotone": sum(bool(r["monotone"]) for r in ref["modes"]), "levels_agree": bool(ref["clusters_consistent_across_levels"]),
            "order_of_mode_4": ref["modes"][3]["order"], "audit_grid": list(audit.pop()), "shape_grid": list(ref["cert_grid"]),
            "points": {k: int(m["mc_points"]) for k, m in man.items()}}


def held_out_references(d: str = DATA_DIR) -> dict:
    """보류 형상 둘의 표 S30 값 — 참조 파일과 실행 manifest에서."""
    out = {}
    for s, tags in HELD_OUT.items():
        with open(os.path.join(d, f"p5_reference_e31_{s}.json"), encoding="utf-8") as f:
            out[s] = reference_column(json.load(f), {k: _run_manifest(d, t) for k, t in tags.items()})
    return out


def additional_references(d: str = DATA_DIR) -> dict:
    """세 형상의 표 S30 값과 모드 판별 — 참조 파일, 실행 manifest, 신경망 기록(순차 풀이, SF, 공동 풀이, 0.55 팔의 SF-2B)에서."""
    out = {}
    for s, sectors in ADDITIONAL_SECTORS.items():
        with open(os.path.join(d, f"p5_reference_e36_{s}.json"), encoding="utf-8") as f:
            ref = json.load(f)
        tags = {"sequential": f"e36_{s}_ps", "joint": f"e37_{s}_joint", "sector": f"e36_{s}_m1"}
        col = reference_column(ref, {k: _run_manifest(d, t) for k, t in tags.items()})
        if col.pop("shape_grid") != col["audit_grid"]:
            raise ValueError(f"{s}: 형상 일치도를 감사 격자에서 재지 않았다")
        chains = [f"{e}_{s}_{c}" for e in ("e36", "e38") for c in ("m1", "m2", "m3", "m4", "p1", "p2", "p3")]
        chains = [t for t in chains if os.path.exists(os.path.join(d, f"p5_neural_{t}_records.jsonl"))]
        recs = {t: st.load(d, t) for t in [tags["sequential"], tags["joint"], *chains]}
        sixth = {k: identification([r for r in recs[tags[k]] if int(r["mode"]) == 6], sectors)["matched"] for k in ("sequential", "joint")}
        out[s] = {**col, "runs": sorted(recs),
                  "identification": identification([r for v in recs.values() for r in v], sectors),
                  "sequential_stage6": sixth["sequential"], "joint_rank6": sixth["joint"]}
    return out


def fem_parity(res: dict, g: dict) -> list:
    """FEM 모드마다 두께 중앙면 반사 패리티 (u, Tu)/(u, u) — 절점을 거울 절점과 맞바꾸고 질량 행렬로 잰다."""
    from ..problems import p5_block as p5
    X = res["mesh"]["nodes"]
    key = lambda A: [tuple(r) for r in np.round(A / 1e-9).astype(np.int64)]  # noqa: E731
    at = {k: i for i, k in enumerate(key(X))}
    mirror = np.array([at[k] for k in key(np.column_stack([X[:, 0], X[:, 1], float(g["h"]) - X[:, 2]]))])
    _, M = p5.assemble(res["mesh"], g, 3)
    out = []
    for v in res["vec_full"].T:
        Tv = (v.reshape(-1, 3)[mirror] * np.array([1.0, 1.0, -1.0])).ravel()
        out.append(float(v @ (M @ Tv) / (v @ (M @ v))))
    return out


def audit_worst_error(grid, g: dict) -> float:
    """인증용 매끈한 장 넷에서 그 격자의 강성·질량 형식이 갖는 상대 오차의 최댓값(기준 격자 96 × 40 × 24, 식 (S2))."""
    from ..problems import p5_block as p5
    return max(max(x["err_a"], x["err_b"]) for x in p5._field_errors(tuple(grid), (96, 40, 24), g, p5.AUDIT_FIELDS))


def sector_string(parity) -> str:
    return "".join("+" if p > 0 else "-" for p in parity)


def solve_l_bracket(structure, level, n_modes: int = 10):
    """(FEM 해, 형상). `structure`는 추가 형상의 이름이거나 (팔 길이, 두께)다."""
    from ..problems import p5_block as p5
    from . import run_p5_neural as run
    a, h = run.E36_NEW[structure] if isinstance(structure, str) else structure
    g = {**run.E21_GEOMETRY, "a": float(a), "h": float(h)}
    return p5.solve(*level, n_modes=n_modes, geometry=g, faces="x0", start_vector="ones"), g


def gap_to_the_lowest_plus_mode(lam, parity, k: int = 6):
    """모드 k에서 그 위 가장 낮은 plus 모드까지의 상대 간격(그런 모드가 없으면 None)."""
    up = [x for x, p in zip(lam[k:], parity[k:]) if p > 0]
    return up[0] / lam[k - 1] - 1 if up else None


def selected_by_the_e36_rule(rows, within: float = E36_SWEEP["within"]) -> list:
    """E36 사전규정 §2의 선정 규칙 — mode 6이 minus이고 그 위 가장 낮은 plus 모드가 `within` 안인 (팔 길이, 두께)."""
    gap = {(r["a"], r["h"]): gap_to_the_lowest_plus_mode(r["lam"], r["parity"]) for r in rows if r["parity"][5] < 0}
    return sorted(k for k, v in gap.items() if v is not None and v <= within)


def sectors_and_certification(structure, grids) -> dict:
    """L-bracket 하나의 계열(최상단 격자의 FEM 모드에서)과 감사 격자 후보마다의 인증 오차."""
    from . import run_p5
    res, g = solve_l_bracket(structure, run_p5.L_LADDER[-1])
    par = fem_parity(res, g)
    print(f"[p5 posthoc] {structure} {sector_string(par)} max ||p| - 1| = {max(abs(abs(p) - 1) for p in par):.1e}", flush=True)
    return {"sectors": sector_string(par), "parity": par, "parity_level": list(run_p5.L_LADDER[-1]),
            "audit_certification": {"x".join(map(str, n)): audit_worst_error(n, g) for n in grids}}


def held_out_main(d: str = DATA_DIR) -> dict:
    from . import manifest
    from . import run_p5_neural as run
    tables = held_out_references(d)
    lb, cc = tables["lb04"], tables["cc07"]
    lb.update(sectors_and_certification((lb["arm"], lb["thickness"]), HELD_OUT_AUDIT_GRIDS["lb04"]))
    cc["audit_certification"] = {"x".join(map(str, n)): audit_worst_error(n, run.E31_GEOMETRY["cc07"]) for n in HELD_OUT_AUDIT_GRIDS["cc07"]}
    out = {"role": "post hoc (r9.14, 2026-12-23); not judgments. The reference information of Tables S30 and S31 for the two held-out geometries, from the "
                   "reference files registered with E31; the sectors of the L-bracket are measured on the finite element modes of the fine level",
           "structures": tables}
    with open(os.path.join(d, OUT_HELD_OUT), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    manifest.write_json(os.path.join(d, f"manifest_{OUT_HELD_OUT}"), manifest.build({
        "driver": "p5_posthoc.held_out_main", "reads": "p5_reference_e31_lb04.json, p5_reference_e31_cc07.json and the manifests of " + ", ".join(
            t for v in HELD_OUT.values() for t in v.values()), "output": OUT_HELD_OUT, "launch": manifest.launch_provenance()}))
    return out


def additional_main(d: str = DATA_DIR) -> dict:
    from . import manifest
    tables = additional_references(d)
    for s, v in tables.items():
        v.update(sectors_and_certification(s, [(n, 12, 12) for n in (24, 30, 36)]))
    sweep = []
    for h in E36_SWEEP["h"]:
        for a in E36_SWEEP["a"]:
            res, g = solve_l_bracket((a, h), E36_SWEEP["level"])
            sweep.append({"a": a, "h": h, "lam": [float(x) for x in res["lam"]], "parity": fem_parity(res, g)})
    out = {"role": "post hoc (r9.13, 2026-12-23); not judgments. structures: refinement, extrapolation, shape agreement, gaps, audit grids, sectors and "
                   "mode identification on the three additional L-brackets, from the reference files registered with E36. sweep: the finite element "
                   "sweep behind the choice of these geometries, all 33 points of the registered range (two of them, h = 0.08 with a = 0.75 and 0.80, had not "
                   "been solved before the registration)",
           "structures": tables, "sweep": sweep, "selected": [list(k) for k in selected_by_the_e36_rule(sweep)]}
    with open(os.path.join(d, OUT_ADDITIONAL), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    manifest.write_json(os.path.join(d, f"manifest_{OUT_ADDITIONAL}"), manifest.build({
        "driver": "p5_posthoc.additional_main", "reads": "p5_reference_e36_*.json, manifests and records of e36, e37 and e38 on lb045, lb055h12 and lb060h12",
        "sweep": {k: list(v) if isinstance(v, tuple) else v for k, v in E36_SWEEP.items()}, "output": OUT_ADDITIONAL, "launch": manifest.launch_provenance()}))
    return out


def main(d: str = DATA_DIR) -> dict:
    out = {"role": "post hoc readings for the r4 manuscript (r3 review of 2026-10-29); not judgments",
           "audit_distance": audit_distance(d), "audit_distance_by_group": ladder_group_distance(d),
           "selection_equivalence": selection_equivalence(d), "order_check": order_and_reorder(d),
           "span_error_by_identification": span_error_by_identification(d)}
    with open(os.path.join(d, OUT), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True,
                  default=lambda v: v.item() if hasattr(v, "item") else str(v))
        f.write("\n")
    return out


if __name__ == "__main__":
    main()
