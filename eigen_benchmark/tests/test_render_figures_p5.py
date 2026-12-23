"""논문4.P5의 그림 시험 — 2026-10-02 test_render_figures.py에서 떼어 냈다(P5 공개본이 이 파일만
담을 수 있도록). 그림은 data/paper4의 커밋된 산출물에서만 그린다."""
import os

import pytest

pytest.importorskip("matplotlib")
from eigen_benchmark.render import figures_p5      # noqa: E402

DATA_P5 = "docs/_generated/data/paper4"


@pytest.mark.parametrize("name", sorted(figures_p5.ALL))
def test_every_p5_figure_writes_a_nonempty_png(tmp_path, name):
    p = figures_p5.ALL[name](DATA_P5, str(tmp_path))
    assert os.path.exists(p) and os.path.getsize(p) > 5000


def test_p5_ladder_threshold_matches_the_driver():
    """그림이 쓰는 해상 문턱은 드라이버가 판정에 쓰는 값과 같아야 한다 — 다르면
    그림과 표가 다른 셀 집합을 그린다."""
    from eigen_benchmark.drivers import run_p5_neural as run
    assert figures_p5.LADDER_RESOLVED == run.LADDER_RESOLVED


def test_p5_atlas_wall_rule_reproduces_the_committed_e13_predictions():
    """그림 1이 테두리로 표시하는 모드는 성분 공유 규칙의 예측이다. E13 두 구조의 예측은
    신경 실행 전에 커밋되었으므로(49460de) 렌더러가 같은 규칙으로 같은 모드를 짚어야 한다."""
    import json
    for tag in ("e13a_thick", "e13b_clamped2"):
        with open(os.path.join(DATA_P5, f"p5_reference_{tag}.json"), encoding="utf-8") as f:
            ref = json.load(f)
        assert figures_p5.predicted_wall(ref["dominant"]) == ref["wall_predicted_at"], tag
    assert figures_p5.predicted_wall(list("zyzzzy")) == 4        # 본실험(관측)


def test_p5_atlas_reads_its_shapes_from_the_committed_artifact_only():
    """렌더러는 FEM을 풀지 않는다 — 문제 모듈을 불러오지 않아야 한다."""
    import inspect
    src = inspect.getsource(figures_p5)
    assert "p5_block" not in src and "solve(" not in src


def test_p5_atlas_adds_the_two_further_structures_with_the_wall_at_mode_four():
    """그림 1 확장(2026-10-09) — L-브래킷과 두 층 구조 행. 두 구조 모두 성분 공유 규칙이 벽을 모드 4로
    짚는다(원고 4.7절, 사전규정 2026-10-04)."""
    import json
    tags = [t for t, *_ in figures_p5.ATLAS]
    assert tags[-3:] == ["e21_lbracket", "e22_bilayer", "e25_tbracket"]
    assert set(figures_p5.ATLAS_EXTRA) == set(tags[-3:])
    for tag in figures_p5.ATLAS_EXTRA:
        p = os.path.join(DATA_P5, f"p5_mode_atlas_{tag}.json")
        if not os.path.exists(p):
            continue                       # T-브래킷 도감은 참조 뒤에 만든다(run_p5.extra_atlas)
        with open(p, encoding="utf-8") as f:
            atlas = json.load(f)
        assert figures_p5.predicted_wall([m["dominant"] for m in atlas["modes"]]) == 4, tag


def test_block_faces_skip_inner_faces_and_keep_the_default_order():
    import numpy as np
    axes = (np.linspace(0, 1, 3), np.linspace(0, 1, 2), np.linspace(0, 1, 2))
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    full = figures_p5._block_faces(P)
    assert len(full) == 10
    assert len(figures_p5._block_faces(P, frozenset({"x1"}))) == 9
    assert np.array_equal(figures_p5._block_faces(P, frozenset()), full)


def test_p5_stage6_counts_match_the_committed_auxiliary_reading():
    """그림 5가 쓰는 문턱 아래 시드 수 세기는 E21h 보조 판독(`p5_exploit.e21h_aux`, 커밋된
    `p5_exploit_e21h_hist.csv`)이 같은 이력에서 센 값과 같아야 한다 — 다르면 그림과 원고 본문이 다른 수를 말한다."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(DATA_P5, "p5_exploit_e21h_hist.csv"), encoding="utf-8")))
    assert {r["tag"] for r in rows} == {tag for tag, *_ in figures_p5.STAGE6[:3]}
    p23 = os.path.join(DATA_P5, "p5_exploit_e23_hist.csv")        # r2: E23 두 조건(보조 판독이 생긴 뒤)
    if os.path.exists(p23):
        r23 = list(csv.DictReader(open(p23, encoding="utf-8")))
        assert {r["tag"] for r in r23} == {tag for tag, *_ in figures_p5.STAGE6[3:5]}
        rows += r23
    for thr in (1.45, 1.32):
        for r in rows:
            its, n = figures_p5.stage6_counts(DATA_P5, r["tag"], threshold=thr)
            i = int(r["it"]) // int(its[1] - its[0])
            assert int(its[i]) == int(r["it"])
            assert int(n[i]) == int(r[f"n_below_{thr:g}"]), (r["tag"], r["it"], thr)


def test_p5_stage6_panel_c_holds_conditions_iii_to_viii_of_table_6():
    """그림 6(c)는 표 6의 (iii)–(viii) 여섯 조건이고, 색은 범주형 슬롯 1–6을 고정 순서로 쓴다(순환 금지)."""
    tags = [t for t, *_ in figures_p5.STAGE6]
    assert tags == ["e21lb_s6_norm_x4", "e21lb_s6_raw_x4", "e21lb_s6_norm_w256", "e21lb_s6_norm_x4lo",
                    "e21lb_s6_norm_ff", "e21lb_s6_raw_ff"]
    assert [c for _, _, c, _ in figures_p5.STAGE6] == [figures_p5.C_DIAG, figures_p5.C_EXACT, figures_p5.C_QR,
                                                     figures_p5.C_FIXED, figures_p5.C_REORTH, figures_p5.C_SLOT6]
    assert len({str(ls) for *_, ls in figures_p5.STAGE6}) == 6


def test_p5_stage6_reductions_follow_the_fourfold_schedule():
    """세로선의 학습률 감소 시점은 반복 4배 일정의 StepLR(주기 = 반복 // 3)과 같아야 한다."""
    step = 80_000 // 3
    assert figures_p5.STAGE6_REDUCTIONS == (step, 2 * step)


def test_strong_form_figure_maps_stages_to_modes_and_reads_the_green_split(tmp_path):
    """그림 7(r2) — 단계 → 참조 모드 지도(MAC < 0.9는 0)와 Green 분해 산점도. 합성 기록으로 시험하고, Green 산출물이
    없는 구조는 (c)에서 빠진다."""
    import csv as csv_
    import json
    strong = "p5_pinn_3d[strong form, orthogonality penalty]"
    order = {1: 2, 2: 1, 3: 6, 4: 5, 5: 3, 6: 4}
    def rows(cond):
        return [{"arm": strong, "condition": cond, "mode": k, "seed": s, "outcome": "spurious",
                 "matched_mode": order[k], "mac": 0.97 if s < 15 else 0.5, "e_lam": 0.4}
                for k in range(1, 7) for s in range(20)]
    for name, cond in (("e24_pinn_thick", "resampled"), ("e24_pinn_lb", "mc")):
        with open(tmp_path / f"p5_neural_{name}_records.jsonl", "w", encoding="utf-8") as f:
            for r in rows(cond):
                f.write(json.dumps(r) + "\n")
    cnt = figures_p5.stage_mode_counts(rows("mc"))
    assert cnt[(1, 2)] == 15 and cnt[(1, 0)] == 5 and sum(cnt.values()) == 120
    with open(tmp_path / "p5_exploit_green_e24_pinn_thick.csv", "w", encoding="utf-8", newline="") as f:
        w = csv_.DictWriter(f, fieldnames=["Lam_grid", "lam_param", "surface_work"])
        w.writeheader()
        for i in range(30):
            w.writerow({"Lam_grid": 0.05, "lam_param": 0.05 + 0.02 * i, "surface_work": -0.02 * i})
    p = figures_p5.fig_strong(data_dir=str(tmp_path), outdir=str(tmp_path))
    assert os.path.getsize(p) > 10_000


def test_readouts_figure_carries_the_committed_first_pass_and_original_totals():
    """그림 7은 원고 표 5를 옮긴다 — 여덟 구조의 계산된 그대로·정렬 합계는 커밋된 사후 판독(order_check)과 같아야 한다."""
    import json
    with open(os.path.join(DATA_P5, "p5_posthoc.json"), encoding="utf-8") as f:
        oc = json.load(f)["order_check"]
    rows = {(g, r): (c, o) for g, r, n, c, o, rr, cost in figures_p5.READOUTS}
    for group, run in (("original", "Original setting"), ("first_pass", "First pass")):
        lads = {k: v for k, v in oc[group]["ladders"].items() if k != "(viii) normalized"}
        assert rows[("Eight structures", run)] == (sum(v["accurate"] for v in lads.values()),
                                                   sum(v["reordered_accurate"] for v in lads.values()))
    for lab, key in (("(iii) Clamped–clamped block", "(iii)"), ("(v) Near-degenerate section", "(v)"),
                     ("(vi) L-bracket", "(vi)")):
        v = oc["first_pass"]["ladders"][key]
        assert rows[(lab, "First pass")] == (v["accurate"], v["reordered_accurate"])


def test_order_check_figure_reads_the_thresholds_of_the_manuscript():
    """그림 6의 문턱: 등록 t = 0.05와, δ² ≤ 10⁻³·ξ ≤ 4.4 × 10⁻³에서 감사 고유값의 e_λ = 0.05를 인증하는 식 (9)의
    t_req = 1 − (1 − β)(1 − ξ)/(1 + e_λ) = 0.0528(원고 3.3절, 보충 Note S9; r6.5에서 R(u) 기준 0.0569를 바꿨다)."""
    from eigen_benchmark.drivers import p5_posthoc as ph
    assert figures_p5.ORDER_T == ph.ORDER_T == 0.05
    assert figures_p5.ORDER_T_CERT == round(1 - (1 - 1e-3) * (1 - 4.4e-3) / 1.05, 4) == 0.0528


def test_algebra_band_holds_every_cell_with_a_residual_and_reads_c_from_the_mass_weighted_form():
    """그림 5(b)의 띠 1 − cζ/(1 + ζ)(r6.4): c는 ζ > 0.05인 저장 관행 셀의 (1 − 비)(1 + ζ)/ζ 범위이므로 그 셀이 모두 띠
    안에 든다. 학습 몫이 질량 가중 평균이고 잔차의 몫이 정확히 뺀 출력의 절반이면 c = 0.5이다."""
    import csv
    rows = [{"stage": "5", "ratio_mean": str(1 - 0.5 * z / (1 + z)), "leak_mean": str(z)} for z in (0.1, 1.0, 10.0)]
    rows.append({"stage": "3", "ratio_mean": "0.1", "leak_mean": "5.0"})
    assert figures_p5.algebra_band(rows) == pytest.approx((0.5, 0.5), rel=1e-12)
    with open(os.path.join(DATA_P5, "p5_exploit_e32_mechanism.csv"), encoding="utf-8") as f:
        mech = list(csv.DictReader(f))
    lo, hi = figures_p5.algebra_band(mech)
    assert 0.40 < lo < hi < 0.95
    for r in mech:
        z, y = float(r["leak_mean"]), float(r["ratio_mean"])
        if int(r["stage"]) >= 4 and z > figures_p5.ALGEBRA_BAND_ZETA:
            assert 1 - hi * z / (1 + z) - 1e-12 <= y <= 1 - lo * z / (1 + z) + 1e-12


# ── 지금 원고의 그림(2026-11-24부터) ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(figures_p5.MANUSCRIPT))
def test_every_manuscript_figure_writes_a_nonempty_png(tmp_path, name):
    p = figures_p5.MANUSCRIPT[name](DATA_P5, str(tmp_path))
    assert os.path.basename(p) == f"{name}.png" and os.path.getsize(p) > 5000
    assert not os.path.exists(os.path.join(str(tmp_path), "p5_fig_ladder.png"))


def test_the_zeta0_panel_reproduces_the_registered_chain_counts():
    """그림 3(d)의 E33 점은 등록 판정(`docs/paper4-p5/e33/judge_chain.txt`)의 센 시드·정확 시드와 같아야 한다."""
    pts = {(g, k): (a, n) for g, k, z, cls, a, n in figures_p5.e33_chain_points()}
    assert pts == {("thick", 3): (20, 20), ("thick", 4): (20, 20), ("thick", 5): (17, 20), ("thick", 6): (17, 17),
                   ("bilayer", 3): (20, 20), ("bilayer", 4): (20, 20), ("bilayer", 5): (10, 20),
                   ("bilayer", 6): (0, 10)}
    assert len(figures_p5.e33_calibration_points()) == 13


def test_the_readouts_reproduce_the_first_pass_totals():
    """그림 5의 수는 보충 표 S25와 같다: 여덟 구조 859 → 932 → 934(안정 921), 초기 구성 539 → 542."""
    rows = {r[0]: r[1:] for r in figures_p5.m_readout_rows(DATA_P5)}
    assert rows["Resampled configuration"] == (960, 859, 932, 934, 921)
    assert rows["Initial configuration"] == (960, 539, 542, None, None)
    assert rows["(iii) Clamped–clamped block"] == (120, 79, 116, 118, 118)


def test_the_stage6_panel_reads_mode_8_in_every_seed_and_shows_the_median_seed():
    """그림 1(c)(r8.2의 (d)): 재표본 구성의 단계 6 출력은 20 시드 모두 FEM 모드 8에 가장 가깝고, 다시 잰 감사 Λ는 기록과
    같으며, 그린 시드는 모드 8과의 MAC이 시드 중앙값에 가장 가까운 시드다(`p5_exploit.median_seed`와 같은 규칙)."""
    import csv
    import json
    import numpy as np
    rows = figures_p5.stage6_rows(DATA_P5)
    assert len(rows) == 20 and {r[2] for r in rows} == {8}
    mac = np.array([r[3] for r in rows])
    assert mac.min() > 0.98
    with open(os.path.join(DATA_P5, "p5_exploit_e1_lbracket_stage6.csv"), encoding="utf-8") as f:
        assert max(float(r["rel_dlam"]) for r in csv.DictReader(f)) < 1e-9
    with open(os.path.join(DATA_P5, "manifest_p5_exploit_e1_lbracket_stage6.json"), encoding="utf-8") as f:
        man = json.load(f)
    assert man["show_seed"] == rows[int(np.argmin(np.abs(mac - np.median(mac))))][0]
    assert man["target_mac"]["n_best"] == 20 and man["target"] == figures_p5.E1S6_FIG_TARGET


def test_the_stage6_arrows_point_normal_to_the_plate_for_mode_6_and_in_the_plate_plane_for_the_output():
    """그림 1(c)의 두 화살표 점(`E1S6_FIG_POINTS`)에서 FEM 모드 6은 판에 수직(z)으로, 단계 6 출력은 판의 평면 안에서
    움직인다 — 캡션과 보충 Note S2의 수(z 성분 0.96·0.95 대 0.06·0.01)와 같다."""
    import numpy as np
    marks = figures_p5.stage6_marks(DATA_P5)
    share = {k: [abs(u[2]) / np.linalg.norm(u) for _, u in v] for k, v in marks.items()}
    assert [round(x, 2) for x in share[("fem", 6)]] == [0.96, 0.95]
    assert [round(x, 2) for x in share[("network", 6)]] == [0.06, 0.01]
    for (p, _), q in zip(marks[("fem", 6)], figures_p5.E1S6_FIG_POINTS):
        assert np.allclose(p, q)


def test_the_added_stage_panel_reads_the_registered_one_stage_run():
    """그림 1(d)(r8.5): 단계 하나를 더한 실행(E29)에서 단계 7은 20 시드 모두 사다리 안정이고 단계 6을 울린다(하강 0.159–0.180);
    단계 7은 18 시드에서 모드 6, 2 시드에서 모드 6·7의 섞임이다. 다시 만든 단계 6의 Λ는 그림 1(c)와 같고 단계 7의 Λ는 기록과
    같다. 두 판독의 수는 표 3과 판독 요약(`p5_exploit_rr_e29.json`)의 수다: 정확 셀 100 → 118, 여섯 모드가 모두 정확한 시드
    0 → 18, 울리지 않은 부정확 셀 20 → 2, 비용 1.27."""
    import json
    rows = figures_p5.stage7_rows(DATA_P5)
    assert len(rows) == 20 and all(r["flag6"] for r in rows)
    assert sorted(r["ident7"] for r in rows) == ["6"] * 18 + ["mixture"] * 2
    assert all(r["mac7_m6"] >= 0.9 for r in rows if r["ident7"] == "6")
    assert round(min(r["drop"] for r in rows), 3) == 0.159 and round(max(r["drop"] for r in rows), 3) == 0.180
    with open(os.path.join(DATA_P5, "manifest_p5_exploit_e1_lbracket_stage7.json"), encoding="utf-8") as f:
        man = json.load(f)
    with open(os.path.join(DATA_P5, "manifest_p5_exploit_e1_lbracket_stage6.json"), encoding="utf-8") as f:
        assert man["show_seed"] == json.load(f)["show_seed"] == 7
    ck, sm = man["checks"], man["summary"]
    assert ck["max_rel_dlam6_vs_stage6"] < 1e-12 and ck["max_rel_dlam7_record"] < 1e-9
    assert ck["max_shape6_diff_vs_stage6"] < 1e-5 and ck["readouts_match_rr_summary"]
    assert sm["flags_stage6"] == sm["stage7_stable"] == 20
    assert sm["six_stages"] == {"accurate": 100, "all_accurate_seeds": 0, "silent": 20}
    assert sm["seven_reordered"] == {"accurate": 118, "all_accurate_seeds": 18, "silent": 2}
    assert f"{sm['cost_ratio']:.2f}" == "1.27"
    r7 = [r for r in rows if r["seed"] == man["show_seed"]][0]
    assert (round(r7["Lam7"], 3), round(r7["mac7_m6"], 3), round(r7["drop"], 3)) == (1.326, 0.937, 0.170)


def test_the_added_stage_arrows_point_normal_to_the_plate_like_mode_6():
    """그림 1(d) 가운데 칸: (c)와 같은 두 점에서 단계 7 출력은 FEM 모드 6처럼 판에 수직(z)으로 움직인다(z 성분 0.97·0.92,
    모드 6은 0.96·0.95) — 보충 Note S2의 수."""
    import numpy as np
    marks = figures_p5.stage7_marks(DATA_P5)
    assert list(marks) == [("network", 7)]
    assert [round(abs(u[2]) / np.linalg.norm(u), 2) for _, u in marks[("network", 7)]] == [0.97, 0.92]
    for (p, _), q in zip(marks[("network", 7)], figures_p5.E1S6_FIG_POINTS):
        assert np.allclose(p, q)


def test_the_panel_a_overlays_the_resampled_audit_values_of_the_same_seeds():
    """그림 1(a)(r8.5)의 마름모: 재표본 구성(그림 1(c)의 실행)에서 같은 20 시드의 모드 4는 모두 정확하고, 감사 고유값은
    λ₄의 1.018–1.030배, 감사/훈련 비의 중앙값은 1.07이다(초기 구성은 107)."""
    import json
    import numpy as np
    from eigen_benchmark.drivers import p5_stats as st
    with open(os.path.join(DATA_P5, "manifest_p5_exploit_e1_lbracket_stage6.json"), encoding="utf-8") as f:
        tag = json.load(f)["tag"]
    rs = [r for r in figures_p5._jsonl(DATA_P5, f"p5_neural_{tag}_records.jsonl") if r["mode"] == 4]
    ini = [r for r in figures_p5._jsonl(DATA_P5, f"p5_neural_{figures_p5.E1_FIG_TAG}_records.jsonl") if r["mode"] == 4]
    assert sorted(r["seed"] for r in rs) == sorted(r["seed"] for r in ini) == list(range(20))
    assert all(r["outcome"] == "correct" and st.accurate(r) for r in rs)
    assert not any(st.accurate(r) or r["outcome"] == "correct" for r in ini)
    q = [r["Lam"] / r["Lam_ref"] for r in rs]
    assert 1.0 < min(q) and round(max(q), 3) <= 1.030
    assert f"{np.median([r['Lam'] / r['Lam_train'] for r in rs]):.2f}" == "1.07"
    assert f"{np.median([r['Lam'] / r['Lam_train'] for r in ini]):.0f}" == "107"


# ── 계열 그림(2026-12-17) ─────────────────────────────────────────────────

def test_sector_figure_reads_the_reference_free_selection_margins_of_section_6_2():
    """그림 5(a)(b): E35 단계 6 후보(표 4의 다섯 조건, 20시드씩). minus가 40시드 모두 plus보다 낮고, 기준 없는 선택의 여유
    (Λ_p − Λ_m)/Λ_m이 6.2절의 19.7–21.9%(L-브래킷)·1.15–2.84%(held-out L-브래킷)이며, 참조는 E35 결과 문서의 값이다."""
    np = pytest.importorskip("numpy")
    c = figures_p5.e35_stage6_candidates(DATA_P5)
    assert list(c) == ["lb05", "lb04"]
    assert [round(c["lb05"]["lam"][k], 4) for k in (6, 8)] == [1.2879, 1.5738]
    assert [round(c["lb04"]["lam"][k], 4) for k in (6, 7)] == [1.6321, 1.6801]
    for s, (lo, hi), fmt in (("lb05", ("19.7", "21.9"), "{:.1f}"), ("lb04", ("1.15", "2.84"), "{:.2f}")):
        assert sorted(c[s]["conds"]) == sorted(k for k, *_ in figures_p5.SECTOR_FIG_CONDS)
        assert all(sorted(v) == list(range(20)) for v in c[s]["conds"].values())
        m = np.array([c[s]["margin"][sd] for sd in range(20)])
        assert (m > 0).all()
        assert (fmt.format(100 * m.min()), fmt.format(100 * m.max())) == (lo, hi)


def test_sector_figure_reads_the_merge_order_of_section_6_4():
    """그림 5(c): held-out L-브래킷 SF-2B(E38) 20시드에서 mode 6·7에 선 후보의 부호 있는 오차 Δ = Λ − λ. 시드 3만 식 (14)를
    어겨 순서가 뒤집혔고, 모든 시드에서 Δ6 > Δ7이며, 상대 감사 여유는 0.11–2.60%다. 6.4절의 수(+0.06649, +0.01654, 0.04995,
    0.04801, 0.00194)는 본문에 적은 다섯 자리 고유값(1.69861, 1.69667, 1.63212, 1.68013)끼리의 차다 — 정확값으로는 Δ7
    0.0165485, 차 0.0499429, 간격 0.0480043(넘은 폭 0.00194는 같다)."""
    o = figures_p5.e38_merge_order(DATA_P5)
    assert o["seeds"] == list(range(20))
    assert set(o["sectors"].values()) == {("minus", 4, "plus", 3)}
    lam6, lam7 = round(o["lam"][6], 5), round(o["lam"][7], 5)
    L6, L7 = round(o["d6"][3] + o["lam"][6], 5), round(o["d7"][3] + o["lam"][7], 5)
    assert (L6, L7, lam6, lam7) == (1.69861, 1.69667, 1.63212, 1.68013)
    assert [round(v, 5) for v in (L6 - lam6, L7 - lam7, (L6 - lam6) - (L7 - lam7), lam7 - lam6)] == \
        [0.06649, 0.01654, 0.04995, 0.04801]
    assert round(o["d6"][3] - o["d7"][3] - o["gap"], 5) == 0.00194
    assert f"{100 * o['gap'] / o['lam'][6]:.2f}" == "2.94"
    assert o["reversed"] == [3]
    assert all(o["d6"][s] > o["d7"][s] for s in o["seeds"])
    marg = [o["margin"][s] for s in o["seeds"]]
    assert (f"{100 * min(marg):.2f}", f"{100 * max(marg):.2f}") == ("0.11", "2.60")


# ── 2026-12-22 — 그림 안의 제목은 캡션으로, 기호는 본문 정의와 같게 ─────────────────

def _drawn(monkeypatch, name):
    """저장 직전의 그림 — 파일을 쓰지 않고 그림 안의 글자를 읽는다."""
    got = {}

    def keep(fig, outdir, fname):
        got["fig"] = fig
        return fname
    monkeypatch.setattr(figures_p5, "_save", keep)
    figures_p5.MANUSCRIPT[name](DATA_P5, "unused")
    return got["fig"]


def _words(fig):
    import matplotlib.text as mtext
    return [t.get_text() for t in fig.findobj(mtext.Text) if t.get_text().strip()]


@pytest.mark.parametrize("name, letters", [("p5m_fig_two_failures", "abcd"), ("p5m_fig_algebra", "abcd"),
                                           ("p5m_fig_sectors", "abc"), ("p5m_fig_order_check", "ab")])
def test_manuscript_panels_carry_a_bold_letter_instead_of_a_title(monkeypatch, name, letters):
    """그림 안에 제목·캡션을 넣지 않고 칸은 소문자 글자로 부른다."""
    fig = _drawn(monkeypatch, name)
    titles = [t for ax in fig.axes for t in (ax.title, ax._left_title, ax._right_title) if t.get_text()]
    assert sorted(t.get_text() for t in titles) == list(letters)
    assert all(t.get_fontweight() == "bold" for t in titles)
    assert not any(f"({c})" in w for w in _words(fig) for c in "abcd")


def test_manuscript_figure_labels_follow_the_definitions_of_the_text(monkeypatch):
    """드리프트는 비대각 성분의 최댓값 max_{i≠j}|C_ij|(식 (5) 뒤), 그림 3b 띠의 계수는 셀 평균에서 얻은 c_eff(4.2절), 울림은
    t보다 큰 하강에만(알고리즘 1), 감사 격자는 학습 손실에만 쓰지 않는다(식 (3)의 저장 격자이기도 하다, 2.2절)."""
    a = "\n".join(_words(_drawn(monkeypatch, "p5m_fig_algebra")))
    assert "max|C|" not in a and "i≠j" in a
    assert "\\rm eff" in a and "\\rm res" not in a
    o = "\n".join(_words(_drawn(monkeypatch, "p5m_fig_order_check")))
    assert "≤ t:\nnot flagged" in o and "below t" not in o
    p = "\n".join(_words(_drawn(monkeypatch, "p5m_fig_pipeline")))
    assert "never used for training" not in p and "not used in the training loss" in p
    assert "Raw output" in p


# ── 2026-12-22 — 그림 해상도 ──────────────────────────────────────────

def _png_size(path):
    """PNG 머리에서 읽은 (가로 화소, 세로 화소, 가로 dpi, 세로 dpi)."""
    import struct
    with open(path, "rb") as f:
        data = f.read()
    w, h = struct.unpack(">II", data[16:24])
    i = data.index(b"pHYs") + 4
    x, y, unit = struct.unpack(">IIB", data[i:i + 9])
    assert unit == 1                        # 1 m당 화소
    return w, h, 0.0254 * x, 0.0254 * y


@pytest.mark.parametrize("name", sorted(figures_p5.PLACED_WIDTH_IN))
def test_manuscript_figures_reach_600_dpi_at_the_width_they_are_placed(tmp_path, name):
    """그림의 하한(combination art, 600 dpi)을 파일에 적힌 dpi와 원고에 놓인 폭 모두에서 넘는다. 여백을 잘라 저장하므로 파일의
    폭이 놓이는 폭보다 좁을 수 있고(그림 2: 6.12 in → 6.85 in), 그때는 파일의 dpi가 600이어도 원고에서는 모자란다."""
    fn = figures_p5.MANUSCRIPT.get(name) or figures_p5.ALL[name]
    w, _, xdpi, ydpi = _png_size(fn(DATA_P5, str(tmp_path)))
    assert min(xdpi, ydpi) >= 600
    assert w / figures_p5.PLACED_WIDTH_IN[name] >= 600
