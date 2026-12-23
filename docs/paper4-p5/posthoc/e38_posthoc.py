"""E38의 사후·보조 판독 — 비용, 자리별 e_λ(SF-2B, SF-B, 같은 모드 대조), 실패 칸의 시드 군집, e_λ 문턱 민감도, lb055h12의 정렬(+1), 등록 예측 대조.
판정은 `p5_e38_summary.json`이다.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e38_posthoc.py > docs/paper4-p5/posthoc/e38_posthoc.txt
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st  # noqa: E402
from eigen_benchmark.drivers import run_p5_neural as run  # noqa: E402

D = "docs/_generated/data/paper4"
SHAPES = run.E38_STRUCTURES
CTRL = {"lb04": ("e31_lb04_fp", "첫 통과"), "lb05": ("e21lb_exact_mc1", "첫 통과"), "lb055h12": ("e36_lb055h12_ps", "PS")}
summ = json.load(open(os.path.join(D, "p5_e38_summary.json"), encoding="utf-8"))
S = summ["shapes"]


def pct(x):
    return f"{100 * x:.2f}%"


def rounds_of(cands):
    """등록된 규칙(`p5_stats.e36_next`)을 기록에서 되풀이한다 — 깊이 0이 아닌 라운드마다 다음에 풀 계열들."""
    depth, out = {c: 0 for c in st.E36_SECTORS}, []
    while True:
        o = st.e36_next({c: cands[c][:depth[c]] for c in depth})
        if o["done"]:
            return out
        if min(depth.values()) > 0:
            out.append(o["extend"])
        for c in o["extend"]:
            depth[c] += 1


def lam_of(s):
    return {int(k): float(v["lam_star"]) for k, v in run._reference(D, run.E36_REF[s]).items()}


def seconds(tag):
    with open(os.path.join(D, f"p5_neural_{tag}.csv"), encoding="utf-8") as f:
        return float(sum(float(r["seconds"]) for r in csv.DictReader(f)))


def seq_of(s, tag_of=None):
    m = st.e36_merge(st.e36_cands(D, s, tag_of=tag_of))
    return {k: [r for _, _, r in v] for k, v in m.items()}, m


def ctrl_by(s):
    by = defaultdict(dict)
    for r in st.load(D, CTRL[s][0]):
        by[int(r["seed"])][int(r["mode"])] = r
    return by


def elam(r, i, lam):
    return (st._lam_of(r) - lam[i]) / lam[i]


def ok(r, i, lam, thr=0.05):
    return st.e36_position_ok(r, i, lam, elam_max=thr) and st._stable(r)


# ── 1. 규칙의 동작 ─────────────────────────────────────────────────────────────────────────────
print("# 1. 규칙의 동작(`p5_stats.e36_next`를 기록에서 되풀이)")
rounds = [r for s in SHAPES for r in rounds_of(st.e36_cands(D, s, tag_of=run.e38_tag))]
print(f"- 깊이 0이 아닌 라운드 {len(rounds)}개, 시드의 계열 선택이 갈린 라운드 {sum(len(r) > 1 for r in rounds)}개")

# ── 2. 비용(학습 GPU-시간) ────────────────────────────────────────────────────────────────────
print("\n# 2. 비용 — 학습 GPU-시간(실행 csv `seconds`의 합)")
for s in SHAPES:
    g = S[s]["gpu_seconds"]
    stages = [f"{c}{k}" for c in ("m", "p") for k in range(1, 5) if f"e38_{s}_{c}{k}" in g]
    new = sum(v for t, v in g.items() if t.startswith("e38_")) / 3600
    old = sum(v for t, v in g.items() if t.startswith("e36_")) / 3600
    per = ", ".join(f"{x} {g[f'e38_{s}_{x}'] / 3600:.2f}({g[f'e38_{s}_{x}'] / g[f'e36_{s}_{x}']:.2f}배)" for x in stages)
    line = f"- {s}: {per} → SF-2B {new:.2f}, E36 SF {old:.2f}, 비 {new / old:.2f}"
    if s == "lb055h12":
        ps = seconds("e36_lb055h12_ps") / 3600
        line += f"; PS(+1, 단계 1–7) {ps:.2f} → SF-2B/PS {new / ps:.2f}"
    print(line)
tot_new = sum(v for s in SHAPES for t, v in S[s]["gpu_seconds"].items() if t.startswith("e38_")) / 3600
tot_old = sum(v for s in SHAPES for t, v in S[s]["gpu_seconds"].items() if t.startswith("e36_")) / 3600
print(f"- 합 SF-2B {tot_new:.1f}, E36 SF {tot_old:.1f}, 비 {tot_new / tot_old:.2f}")

# ── 3. 자리별: SF-2B 대 SF-B 대 같은 모드 대조 ────────────────────────────────────────────────
print("\n# 3. 자리별 e_λ(중앙·최대)와 시드 짝 방향 — SF-2B, SF-B(E36), 같은 모드 대조(lb04·lb05 첫 통과, lb055h12 PS)")
fails = {}
for s in SHAPES:
    lam = lam_of(s)
    new, mnew = seq_of(s, run.e38_tag)
    old, _ = seq_of(s)
    by = ctrl_by(s)
    seeds = sorted(new)
    print(f"\n## {s}({len(seeds)}시드), 대조 {CTRL[s][1]} `{CTRL[s][0]}`")
    for i in range(1, 7):
        en = np.array([elam(new[k][i - 1], i, lam) for k in seeds])
        eo = np.array([elam(old[k][i - 1], i, lam) for k in seeds])
        lower = int(sum(abs(en[j]) < abs(eo[j]) for j in range(len(seeds))))
        line = (f"- 자리 {i}: SF-2B {pct(np.median(en))}(최대 {pct(en.max())}), SF-B {pct(np.median(eo))}(최대 {pct(eo.max())}); "
                f"SF-2B가 작은 시드 {lower}/{len(seeds)}, 짝 차 중앙 {100 * np.median(np.abs(en) - np.abs(eo)):+.2f}%p")
        if i <= 5:
            ec = np.array([elam(by[k][i], i, lam) for k in seeds])
            hi = int(sum(abs(en[j]) > abs(ec[j]) for j in range(len(seeds))))
            line += f" | 대조 단계 {i} {pct(np.median(ec))}(최대 {pct(ec.max())}), SF-2B가 큰 시드 {hi}/{len(seeds)}"
        print(line)
    fails[s] = {k: [i + 1 for i in range(6) if not ok(new[k][i], i + 1, lam)] for k in seeds}
    fo = {k: [i + 1 for i in range(6) if not ok(old[k][i], i + 1, lam)] for k in seeds}
    print(f"- SF-2B가 틀린 칸(시드: 자리) {dict((k, v) for k, v in fails[s].items() if v)}")
    print(f"- E36 SF가 틀린 칸(시드: 자리) {dict((k, v) for k, v in fo.items() if v)}")
    lay = defaultdict(int)
    for k in seeds:
        lay["".join(f"{c[0]}{j}" for c, j, _ in mnew[k])] += 1
    print(f"- SF-2B 합친 스펙트럼의 계열·단계 배치 {dict(lay)}")

print("\n## 실패 칸의 시드 군집(SF-2B; 자리 1–6)")
seedmap = defaultdict(list)
for s in SHAPES:
    for k, v in fails[s].items():
        for i in v:
            seedmap[k].append(f"{s}:{i}")
print("- 시드별 틀린 칸:", dict(sorted(seedmap.items())))
inc = {s: set(S[s]["incomplete_seeds"]["sf2b"]) for s in SHAPES}
inc_old = {s: set(S[s]["incomplete_seeds"]["sf_e36"]) for s in SHAPES}
print(f"- 미완전 시드 SF-2B {dict((s, sorted(v)) for s, v in inc.items())}")
print(f"- 미완전 시드 E36 SF {dict((s, sorted(v)) for s, v in inc_old.items())}")
print(f"- SF-2B 미완전이 E36 미완전 안에 있는가: " + ", ".join(f"{s} {len(inc[s] - inc_old[s])}개 밖({sorted(inc[s] - inc_old[s])})"
                                                        for s in SHAPES))

# ── 4. e_λ 문턱 민감도 ─────────────────────────────────────────────────────────────────────────
print("\n# 4. e_λ 문턱 민감도(판정 아님; 등록 0.05, MAC ≥ 0.9·사다리 안정은 그대로) — 완전 수 0.05/0.07/0.10")


def complete_at(seq, lam, thr):
    return {k: bool(len(rs) >= 6 and all(ok(r, i + 1, lam, thr) for i, r in enumerate(rs[:6]))) for k, rs in seq.items()}


for s in SHAPES:
    lam = lam_of(s)
    arms = {"SF-2B": seq_of(s, run.e38_tag)[0], "SF-B": seq_of(s)[0]}
    if s == "lb055h12":
        by = ctrl_by(s)
        arms["PS"] = {k: [by[k][j] for j in range(1, 7)] for k in by}
        arms["정렬(+1)"] = {k: sorted((by[k][j] for j in sorted(by[k]) if j <= 7), key=st._lam_of) for k in by}
    print(f"- {s}: " + ", ".join(f"{n} " + "/".join(str(sum(complete_at(q, lam, t).values())) for t in (0.05, 0.07, 0.10))
                                 for n, q in arms.items()))

# ── 5. lb055h12: SF-2B 대 정렬(+1)(사전규정 §5 끝 — 같은 시드의 PS+1 정렬 결과를 나란히) ───────────
print("\n# 5. lb055h12 — SF-2B·SF-B 대 정렬(+1)(PS 단계 1–7을 감사 Λ로 정렬한 앞 6개), 같은 채점")
s = "lb055h12"
lam = lam_of(s)
by = ctrl_by(s)
arms = {"SF-2B": seq_of(s, run.e38_tag)[0], "SF-B": seq_of(s)[0],
        "정렬(+1)": {k: sorted((by[k][j] for j in sorted(by[k]) if j <= 7), key=st._lam_of) for k in by}}
for n, q in arms.items():
    seeds = sorted(q)
    pos_ok = [sum(ok(q[k][i], i + 1, lam) for k in seeds) for i in range(6)]
    early = st.e38_early_cells({k: q[k][:5] for k in seeds}, lam)
    comp = complete_at(q, lam, 0.05)
    med = [np.median([abs(elam(q[k][i], i + 1, lam)) for k in seeds]) for i in range(6)]
    print(f"- {n}: 완전 {sum(comp.values())}/{len(seeds)} {sorted(k for k, v in comp.items() if v)}; 자리별 정확·안정 {pos_ok}; "
          f"자리 1–5 틀린 칸 {early['inaccurate']}; e_λ 중앙 {[pct(x) for x in med]}")
c2 = complete_at(arms["SF-2B"], lam, 0.05)
cs = complete_at(arms["정렬(+1)"], lam, 0.05)
print(f"- 시드 짝 SF-2B 대 정렬(+1): 둘 다 {sum(c2[k] and cs[k] for k in c2)}, SF-2B만 {sum(c2[k] and not cs[k] for k in c2)}, "
      f"정렬만 {sum(cs[k] and not c2[k] for k in c2)}, 둘 다 아님 {sum(not c2[k] and not cs[k] for k in c2)}")
print("- lb04·lb05는 첫 통과 기록에 `mac_ref`가 없어 정렬(+1)을 같은 채점으로 다시 매기지 않는다.")

# ── 6. 사전규정 §4 예측 대조 ──────────────────────────────────────────────────────────────────
print("\n# 6. 사전규정 §4 예측 대조")
tgt = {"lb04": (16, 19), "lb05": (14, 19), "lb055h12": (7, 9)}
for s in SHAPES:
    v = S[s]
    lam = lam_of(s)
    new = seq_of(s, run.e38_tag)[0]
    by = ctrl_by(s)
    seeds = sorted(new)
    med15 = [np.median([abs(elam(new[k][i - 1], i, lam)) for k in seeds]) for i in range(1, 6)]
    ctl15 = [np.median([abs(elam(by[k][i], i, lam)) for k in seeds]) for i in range(1, 6)]
    print(f"- {s}: 완전 {v['sf2b']['complete_accurate_stable']} (≥ {tgt[s][0]}), 자리 6 "
          f"{v['sf2b']['accurate_stable_by_position']['6']} (≥ {tgt[s][1]}), 자리 3 중앙 {pct(v['prediction']['position3_elam_median'])}"
          f" (≤ 3%), 학습 {v['sf2b']['trainings']}번 깊이 {v['sf2b']['depth']}, 문자열 {v['sf2b']['merged_sector_strings']}; "
          f"자리 1–5 |e_λ| 중앙 SF-2B {[pct(x) for x in med15]} 대 대조 {[pct(x) for x in ctl15]}")
dec = summ["decision"]
print(f"- 자리 1–5 부정확 칸 합 {dec['early_inaccurate']['sf2b']} (≤ {dec['early_inaccurate']['half']}), E36 {dec['early_inaccurate']['sf_e36']}")
print(f"- 판정 {dec['label']}, trade-off {dec['tradeoff']}, 끝난 형상 {dec['finished']}, 빠진 형상 {dec['missing']}")
