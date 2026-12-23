"""E35–E37의 사후·보조 판독 — 등록 문서가 판독량으로 적었으나 판정 파일(`p5_e35_summary.json`–`p5_e37_summary.json`)에 없는 수와 사후 판독을
기록에서 다시 센다.

커밋된 기록만 읽는다(망·GPU 없이). 판정이 아니다.
실행(저장소 루트에서): python docs/paper4-p5/posthoc/e35_e37_posthoc.py > docs/paper4-p5/posthoc/e35_e37_posthoc.txt
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.getcwd())
from eigen_benchmark.drivers import p5_stats as st, run_p5_joint as rj  # noqa: E402
from eigen_benchmark.drivers.run_p5_neural import (E36_REF, _reference, e21d_settings, e31_settings,  # noqa: E402
                                                   e35_tag)

D = "docs/_generated/data/paper4"
FIRST = {"lb05": "e21lb_exact_mc1", "lb04": "e31_lb04_fp"}
CTRL = {**FIRST, "lb045": "e36_lb045_ps", "lb055h12": "e36_lb055h12_ps", "lb060h12": "e36_lb060h12_ps"}
SHAPES = ("lb04", "lb05", "lb045", "lb055h12", "lb060h12")
NEW = ("lb045", "lb055h12", "lb060h12")


def seconds(tag):
    with open(os.path.join(D, f"p5_neural_{tag}.csv"), encoding="utf-8") as f:
        return {int(r["mode"]): float(r["seconds"]) for r in csv.DictReader(f)}


def lam_of(name):
    return {int(k): float(v["lam_star"]) for k, v in _reference(D, name).items()}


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


print("# E35 — 단계 6(20시드 본실행, 5시드 파일럿)")
for s in ("lb05", "lb04"):
    base = e21d_settings() if s == "lb05" else e31_settings("lb04")
    lam = lam_of(base["ref_name"])
    f6 = seconds(FIRST[s])[6]
    print(f"\n## {s}: λ6* {lam[6]:.4f}, λ7* {lam[7]:.4f}, λ8* {lam[8]:.4f}; 첫 통과 단계 6 학습 {f6 / 3600:.2f} GPU-시간"
          f" ({f6 / 20000 * 1000:.0f} ms/반복)")
    main = {}
    for c in ("m", "p", "mq", "q"):
        rs = sorted((r for r in st.load(D, e35_tag(s, c)) if r["mode"] == 6), key=lambda r: r["seed"])
        main[c] = {int(r["seed"]): r for r in rs}
        b = [int(r["best_ref_mode"]) for r in rs]
        bm = max(set(b), key=b.count)
        e = np.array([(r["Lam"] - lam[bm]) / lam[bm] for r in rs])
        mac = [r["mac_ref"][bm - 1] for r in rs]
        sec = seconds(e35_tag(s, c))[6]
        print(f"- {c}: 실제 모드 {dict((k, b.count(k)) for k in sorted(set(b)))}; e_λ(모드 {bm} 대비) {pct(e.min())}–{pct(e.max())}"
              f" 중앙 {pct(np.median(e))}; MAC(모드 {bm}) {min(mac):.4f}–{max(mac):.4f}; MAC(모드 6) 최대"
              f" {max(r['mac_ref'][5] for r in rs):.2e}; MAC(모드 7) {min(r['mac_ref'][6] for r in rs):.3f}–"
              f"{max(r['mac_ref'][6] for r in rs):.3f}; 꼬리 폭 최대 {max(r['ladder_tail_spread'] for r in rs):.1e};"
              f" 학습 {sec / 3600:.2f} GPU-시간 = 첫 통과의 {sec / f6:.2f}배")
    for c in ("m", "p"):
        pil = {int(r["seed"]): r for r in st.load(D, e35_tag(s, c, 5)) if r["mode"] == 6}
        d = [abs(main[c][k]["Lam"] - pil[k]["Lam"]) / pil[k]["Lam"] for k in sorted(pil)]
        same = all(main[c][k]["outcome"] == pil[k]["outcome"] and main[c][k]["best_ref_mode"] == pil[k]["best_ref_mode"]
                   for k in pil)
        print(f"- 파일럿 {c}(학습 {seconds(e35_tag(s, c, 5))[6] / 3600:.2f} GPU-시간): 본실행 시드 0–4와 Λ 상대차 최대"
              f" {max(d):.1e}, 분류·실제 모드 같음 {same}")
    em = np.array([(main["m"][k]["Lam"] - lam[6]) / lam[6] for k in range(20)])
    eq = np.array([(main["mq"][k]["Lam"] - lam[6]) / lam[6] for k in range(20)])
    print(f"- 사후: m 대 mq의 e_λ(모드 6) 중앙 {pct(np.median(em))} 대 {pct(np.median(eq))}, mq가 큰 시드 {int((eq > em).sum())}/20")
    gap = [(main["p"][k]["Lam"] - main["m"][k]["Lam"]) / main["m"][k]["Lam"] for k in range(20)]
    print(f"- 선택 여유: (Λ_p − Λ_m)/Λ_m {pct(min(gap))}–{pct(max(gap))}")

print("\n# E36 — 계열 경계(SF)와 대조군(개발 형상: 첫 통과, 새 형상: PS)")
e36 = json.load(open(os.path.join(D, "p5_e36_summary.json"), encoding="utf-8"))
fails = defaultdict(list)
sf_complete = {}
for s in SHAPES:
    lam = lam_of(E36_REF[s])
    merged = st.e36_merge(st.e36_cands(D, s))
    seeds = sorted(merged)
    by = defaultdict(dict)
    for r in st.load(D, CTRL[s]):
        by[int(r["seed"])][int(r["mode"])] = r
    lay = {tuple(f"{c[0]}{g}" for c, g, _ in merged[k]) for k in seeds}
    print(f"\n## {s}({len(seeds)}시드) — 합친 스펙트럼의 계열·단계 배치 {sorted(lay)}")
    for pos in range(1, 7):
        rr = [merged[k][pos - 1][2] for k in seeds]
        e = np.array([(r["Lam"] - lam[pos]) / lam[pos] for r in rr])
        ok = sum(st.e36_position_ok(r, pos, lam) and st._stable(r) for r in rr)
        line = f"- 자리 {pos}: SF e_λ 중앙 {pct(np.median(e))} 최대 {pct(e.max())}, 정확·안정 {ok}/{len(seeds)}"
        if pos <= 5:
            ec = np.array([(by[k][pos]["Lam"] - lam[pos]) / lam[pos] for k in seeds])
            hi = sum(rr[i]["Lam"] > by[k][pos]["Lam"] for i, k in enumerate(seeds))
            line += f" | 대조 단계 {pos} e_λ 중앙 {pct(np.median(ec))} 최대 {pct(ec.max())}, SF가 높은 시드 {hi}/{len(seeds)}"
        else:
            mac6 = [float(r["mac_ref"][5]) for r in rr]
            line += f" | MAC(모드 6) {min(mac6):.3f}–{max(mac6):.3f}, MAC(모드 7) 최대 {max(float(r['mac_ref'][6]) for r in rr):.3f}"
        print(line)
        for k in seeds:
            r = merged[k][pos - 1][2]
            if not (st.e36_position_ok(r, pos, lam) and st._stable(r)):
                c, g, _ = merged[k][pos - 1]
                fails[s].append((pos, f"{c[0]}{g}", k, round(100 * (r["Lam"] - lam[pos]) / lam[pos], 1),
                                 round(float(r["mac_ref"][pos - 1]), 3), int(r["best_ref_mode"]),
                                 "안정" if st._stable(r) else "불안정"))
    pos_ = st._e36_positions({k: [r for _, _, r in v] for k, v in merged.items()}, lam, 6)
    sf_complete[s] = {k: bool(all(p[1] for p in pp) and len(pp) == 6) for k, pp in pos_.items()}
    print(f"- SF 완전 시드 {sorted(k for k, v in sf_complete[s].items() if v)}")
print("\n## SF가 틀린 칸(자리, 계열·단계, 시드, e_λ %, MAC(제 모드), 실제 모드, 사다리)")
for s in SHAPES:
    print(f"- {s}: {fails[s]}")
seedmap = defaultdict(list)
for s in SHAPES:
    for pos, _, k, *_ in fails[s]:
        seedmap[k].append(f"{s}:{pos}")
print("- 시드별 틀린 칸:", dict(sorted(seedmap.items())))
print("\n## 규칙의 동작")
rounds = [r for s in SHAPES for r in rounds_of(st.e36_cands(D, s))]
split = [r for r in rounds if len(r) > 1]
print(f"- 깊이 0이 아닌 라운드 {len(rounds)}개, 시드의 계열 선택이 갈린 라운드 {len(split)}개")
for s in SHAPES:
    v = e36[s]["sf"]
    print(f"- {s}: 깊이 {v['depth']}, 학습 {v['trainings']}번, 상한 {v['capped']}, 규칙 끝 {v['rule_done']},"
          f" 문자열 {v['merged_sector_strings']}, |패리티| 최솟값 {v['parity_min_abs']:.16f}")
print("\n## 비용(학습 GPU-시간, 실행 csv의 seconds 합)")
for s in SHAPES:
    g = e36[s]["gpu_seconds"]
    sf = sum(v for k, v in g.items() if not k.endswith("_ps")) / 3600
    ps = g.get(f"e36_{s}_ps")
    print(f"- {s}: " + ", ".join(f"{k.rsplit('_', 1)[1]} {v / 3600:.2f}" for k, v in g.items())
          + f" → SF {sf:.2f}" + (f", PS {ps / 3600:.2f}, SF/PS {sf / (ps / 3600):.2f}" if ps else ""))
for s in NEW:
    sec = seconds(f"e36_{s}_ps")
    print(f"- {s} PS 단계별: {[round(sec[k] / 3600, 2) for k in sorted(sec)]}, 단계 7 몫 {sec[7] / sum(sec.values()):.0%}")

print("\n# E37 — 공동 부분공간(블록) 대조군")
e37 = json.load(open(os.path.join(D, "p5_e37_summary.json"), encoding="utf-8"))
for s in ("lb04",) + NEW:
    lam = lam_of(E36_REF[s])
    recs = st.load(D, rj.e37_tag(s))
    print(f"\n## {s}: λ* 1–6 합 {sum(lam[k] for k in range(1, 7)):.4f}")
    for k in range(1, 7):
        rr = sorted((r for r in recs if int(r["mode"]) == k), key=lambda r: r["seed"])
        e = np.array([(float(r["Lam"]) - lam[k]) / lam[k] for r in rr])
        mac = [float(r["mac_ref"][k - 1]) for r in rr]
        best = sorted({int(r["best_ref_mode"]) for r in rr})
        par = [float(r["parity"]) for r in rr]
        ok = sum(st.e36_position_ok(r, k, lam) and st._stable(r) for r in rr)
        line = (f"- 자리 {k}: e_λ 중앙 {pct(np.median(e))} ({pct(e.min())}–{pct(e.max())}), MAC(모드 {k})"
                f" {min(mac):.3f}–{max(mac):.3f}, 실제 모드 {best}, 패리티 {min(par):+.4f}…{max(par):+.4f},"
                f" 꼬리 폭 최대 {max(float(r['ladder_tail_spread']) for r in rr):.1e}, 정확·안정 {ok}/10")
        if best != [k]:
            b = best[0]
            eb = np.array([(float(r["Lam"]) - lam[b]) / lam[b] for r in rr])
            line += (f" | 모드 {b} 대비 e_λ {pct(eb.min())}–{pct(eb.max())}, MAC"
                     f" {min(float(r['mac_ref'][b - 1]) for r in rr):.3f}–{max(float(r['mac_ref'][b - 1]) for r in rr):.3f}")
        if k == 1:
            line += f" | λ₁ 오차 최대가 λ* 1–6 합에서 차지하는 몫 {e.max() * lam[1] / sum(lam[j] for j in range(1, 7)):.2e}"
        print(line)
    jc = {int(k): bool(v) for k, v in e37[s]["complete"].items()}
    sfc = {k: sf_complete[s][k] for k in jc}
    print(f"- 시드 짝(시드 0–9) SF 완전 {sum(sfc.values())} 대 E37 완전 {sum(jc.values())}: SF만"
          f" {sum(sfc[k] and not jc[k] for k in jc)}, E37만 {sum(jc[k] and not sfc[k] for k in jc)}")
    gs = e37[s]["gpu_seconds"] / 3600
    g = e36[s]["gpu_seconds"]
    ps = g.get(f"e36_{s}_ps")
    sfh = sum(v for kk, v in g.items() if not kk.endswith("_ps")) / 3600 * (10 / e36[s]["sf"]["n"])
    print(f"- 비용 {gs:.2f} GPU-시간" + (f", PS의 {gs / (ps / 3600):.2f}배" if ps else "")
          + f", 같은 시드 수로 환산한 SF의 {gs / sfh:.2f}배")

print("\n# 사후: e_λ 문턱 민감도(판정 아님 — 등록 문턱은 0.05; MAC ≥ 0.9·사다리 안정은 그대로)")


def complete_at(seq, lam, thr):
    return {k: bool(len(rs) >= 6 and all(st.e36_position_ok(r, i + 1, lam, elam_max=thr) and st._stable(r)
                                          for i, r in enumerate(rs[:6]))) for k, rs in seq.items()}


for s in SHAPES:
    lam = lam_of(E36_REF[s])
    merged = st.e36_merge(st.e36_cands(D, s))
    sf = {k: [r for _, _, r in v] for k, v in merged.items()}
    arms = {"SF": sf}
    if s in NEW:
        by = defaultdict(dict)
        for r in st.load(D, CTRL[s]):
            by[int(r["seed"])][int(r["mode"])] = r
        arms["PS"] = {k: [by[k][j] for j in range(1, 7)] for k in by}
        arms["정렬(+1)"] = {k: sorted((by[k][j] for j in sorted(by[k]) if j <= 7), key=st._lam_of) for k in by}
    if s in e37:
        jb = defaultdict(dict)
        for r in st.load(D, rj.e37_tag(s)):
            jb[int(r["seed"])][int(r["mode"])] = r
        arms["E37"] = {k: [jb[k][j] for j in range(1, 7)] for k in jb}
    row = []
    for name, seq in arms.items():
        row.append(f"{name} " + "/".join(str(sum(complete_at(seq, lam, t).values())) for t in (0.05, 0.07, 0.10)))
    print(f"- {s}({len(sf)}시드) 완전 수(문턱 0.05/0.07/0.10): " + ", ".join(row))
