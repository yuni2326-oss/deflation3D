"""r4 사후 판독(`p5_posthoc`) — 감사–최상단 거리, 순서 검사의 분모, 정렬 판독, 저장 모드 식별."""
import math

import pytest

from eigen_benchmark.drivers import p5_posthoc as ph
from eigen_benchmark.drivers.run_p5_neural import ladder_tail_spread

LAM = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}


def _rec(seed, stage, mode, mac, lam, lam_ref=None, spread=1e-6, outcome=None):
    ref = LAM[stage] if lam_ref is None else lam_ref
    e = abs(lam - ref) / ref
    acc = mode == stage and mac >= 0.9 and e <= 0.05
    return {"seed": seed, "mode": stage, "matched_mode": mode, "mac": mac, "Lam": lam, "Lam_ref": ref, "e_lam": e,
            "outcome": outcome or ("correct" if acc else "spurious"), "ladder_tail_spread": spread,
            "lam_ladder": [lam, lam, lam, lam]}


def test_d_audit_reads_the_audit_rung_that_the_tail_spread_omits():
    """검토의 반례 — (1.20, 1.00, 1.00, 1.00)은 꼬리 폭이 0이라 안정이지만 감사 값은 최상단에서 20 % 떨어져 있다."""
    lad = [1.20, 1.00, 1.00, 1.00]
    assert ladder_tail_spread(lad) == 0.0
    assert ph.d_audit({"lam_ladder": lad}) == pytest.approx(0.2)


def test_order_check_counts_testable_cells_and_reordering_repairs_a_skip_found_later():
    """시드 0: 단계 2가 모드 4에 서고 단계 3·4가 건너뛴 모드 2·3을 찾았다 — 순서 검사는 단계 2만 울리고, 정렬하면 네 셀이 모두
    맞는다. 시드 1: 단계 3은 형상이 맞고 고유값이 10 % 높으며, 마지막 단계는 모드 1–4 어느 것과도 닮지 않았다(더 높은 모드)."""
    seeds = {0: {1: _rec(0, 1, 1, 1.0, 1.0), 2: _rec(0, 2, 4, 1.0, 4.0), 3: _rec(0, 3, 2, 1.0, 2.0), 4: _rec(0, 4, 3, 1.0, 3.0)},
             1: {1: _rec(1, 1, 1, 1.0, 1.0), 2: _rec(1, 2, 2, 1.0, 2.0), 3: _rec(1, 3, 3, 0.99, 3.3),
                 4: _rec(1, 4, 2, 0.01, 5.5)}}
    c = ph.order_check(seeds)
    assert c["flags"] == [(0, 2)]
    assert (c["accurate"], c["accurate_testable"], c["accurate_flagged"]) == (3, 3, 0)
    assert (c["nonterminal_higher"], c["nonterminal_higher_flagged"]) == (1, 1)
    assert (c["nonterminal_lower"], c["nonterminal_lower_flagged"]) == (1, 0)
    assert (c["nonterminal_other"], c["nonterminal_other_flagged"]) == (1, 0)
    assert (c["terminal_inaccurate"], c["terminal_lower"]) == (2, 1)
    assert c["reordered_accurate"] == 6
    assert c["reorder_fail"] == {"beyond_modes": 1, "mixture": 0, "misaligned": 0, "eigenvalue": 1}


def test_order_check_needs_a_later_stage_that_passes_the_ladder():
    seeds = {0: {1: _rec(0, 1, 1, 1.0, 1.0), 2: _rec(0, 2, 4, 1.0, 4.0), 3: _rec(0, 3, 2, 1.0, 2.0, spread=5e-3),
                 4: _rec(0, 4, 3, 1.0, 3.0)}}
    c = ph.order_check(seeds)
    assert c["flags"] == [(0, 2)]                     # 단계 4(안정, Λ = 3 < 0.95·4)가 대신 울린다
    seeds[0][4]["ladder_tail_spread"] = 5e-3
    assert ph.order_check(seeds)["flags"] == []


def test_holds_modes_is_a_property_of_the_span_not_of_the_order():
    lad = {1: _rec(0, 1, 1, 1.0, 1.0), 2: _rec(0, 2, 2, 1.0, 2.0), 3: _rec(0, 3, 4, 1.0, 4.0), 4: _rec(0, 4, 3, 1.0, 3.0),
           5: _rec(0, 4, 3, 1.0, 3.0)}
    assert ph.holds_modes(lad, 3)
    assert not ph.holds_modes(lad, 4)                 # 단계 1–3이 모드 1·2·4를 담았다
    assert ph.holds_modes(lad, 5)                     # 단계 1–4가 모드 1–4를 담았다(3·4는 바뀐 순서)
    lad[2]["mac"] = 0.84
    assert not ph.holds_modes(lad, 5)


def test_threshold_counts_split_flags_by_accuracy_and_skip_the_probe_stage():
    """r5.3 문턱 민감도: 단계 1..min(마지막−1, 6)을 뒤의 사다리 안정 단계와 견준다. 시드 0은 단계 2가 모드 4에 서고 단계 3이
    3 % 낮다(작은 t에서만 울림). 시드 1은 정확한 단계 2보다 단계 3이 0.5 % 낮다(t = 0에서만 거짓 양성). 단계 5는 보고하지
    않는 덧붙인 단계라 세지 않지만 앞 단계를 울릴 수 있고, 시드 1에서는 사다리를 통과하지 못해 단계 4를 검사하지 못한다."""
    s0 = {1: _rec(0, 1, 1, 1.0, 1.0), 2: _rec(0, 2, 4, 1.0, 4.0, lam_ref=2.0), 3: _rec(0, 3, 2, 1.0, 3.88, lam_ref=3.0),
          4: _rec(0, 4, 4, 1.0, 4.0), 5: _rec(0, 4, 4, 1.0, 9.0)}
    s1 = {1: _rec(1, 1, 1, 1.0, 1.0), 2: _rec(1, 2, 2, 1.0, 2.0), 3: _rec(1, 3, 2, 1.0, 1.99, lam_ref=3.0),
          4: _rec(1, 4, 4, 1.0, 4.0), 5: _rec(1, 4, 4, 1.0, 0.5, spread=5e-3)}
    c0 = ph.threshold_counts({0: s0, 1: s1}, 0.0, last_reported=4)
    assert (c0["inaccurate"], c0["inaccurate_flagged"]) == (3, 1)
    assert (c0["accurate_testable"], c0["accurate_flagged"]) == (4, 1)
    assert c0["accurate_deepest_drop"] == pytest.approx(0.005)
    c2 = ph.threshold_counts({0: s0, 1: s1}, 0.02, last_reported=4)
    assert (c2["inaccurate_flagged"], c2["accurate_flagged"]) == (1, 0)
    c5 = ph.threshold_counts({0: s0, 1: s1}, 0.05, last_reported=4)
    assert (c5["inaccurate_flagged"], c5["accurate_flagged"]) == (0, 0)
    assert ph.THRESHOLDS == (0.0, 0.01, 0.02, 0.03, 0.05)


def test_drop_rows_record_the_deepest_drop_that_the_order_check_compares_with_t():
    """r6.2 검토 그림 자료: 단계마다 뒤의 사다리 안정 단계 가운데 가장 깊은 하강. 어느 t에서든 하강 > t인 행의 수가
    `threshold_counts`의 울림과 같고, 퇴화 군집 안의 짝은 `same_cluster`로 표시된다."""
    s0 = {1: _rec(0, 1, 1, 1.0, 1.0), 2: _rec(0, 2, 4, 1.0, 4.0, lam_ref=2.0), 3: _rec(0, 3, 2, 1.0, 3.88, lam_ref=3.0),
          4: _rec(0, 4, 4, 1.0, 4.0), 5: _rec(0, 4, 4, 1.0, 9.0)}
    s1 = {1: _rec(1, 1, 1, 1.0, 1.0), 2: _rec(1, 2, 2, 1.0, 2.0), 3: _rec(1, 3, 2, 1.0, 1.99, lam_ref=3.0),
          4: _rec(1, 4, 4, 1.0, 4.0), 5: _rec(1, 4, 4, 1.0, 0.5, spread=5e-3)}
    s1[2]["cluster"] = s1[3]["cluster"] = [2, 3]
    rows = ph.drop_rows("g", "x", {0: s0, 1: s1}, last_reported=4)
    assert len(rows) == 8 and {r["stage"] for r in rows} == {1, 2, 3, 4}
    r02 = next(r for r in rows if (r["seed"], r["stage"]) == (0, 2))
    assert r02["class"] == "higher" and r02["by_stage"] == 3 and r02["drop"] == pytest.approx(0.03)
    r12 = next(r for r in rows if (r["seed"], r["stage"]) == (1, 2))
    assert r12["class"] == "accurate" and r12["drop"] == pytest.approx(0.005) and r12["same_cluster"]
    r14 = next(r for r in rows if (r["seed"], r["stage"]) == (1, 4))
    assert not r14["testable"] and r14["drop"] == ""            # 덧붙인 단계 5는 사다리를 통과하지 못했다
    for t in (0.0, 0.01, 0.02, 0.05):        # t = 0.03은 시드 0의 3 % 하강과 같아 반올림이 가르는 경계다
        c = ph.threshold_counts({0: s0, 1: s1}, t, last_reported=4)
        hit = [r for r in rows if r["drop"] != "" and r["drop"] > t]
        assert sum(r["class"] == "accurate" for r in hit) == c["accurate_flagged"]
        assert sum(r["class"] != "accurate" for r in hit) == c["inaccurate_flagged"]


def test_audit_distance_leaves_out_the_arms_that_the_paper_does_not_report(tmp_path):
    """원시 저장 출력에 대각 뺄셈을 쓴 arm과 그 재직교 변형은 빼고 그 수를 남긴다. 저장 관행·정확 사영·QR은 변분 묶음에,
    강형식은 따로 센다."""
    import json
    arms = {"x": "p5_neural_3d[exact projection]", "q": "p5_neural_3d[qr projection]",
            "o": "p5_neural_3d[diagonal projection, orthogonalized storage]", "a": "p5_neural_3d[diagonal projection]",
            "r": "p5_neural_3d[reorth diagonal projection]", "pinn_l": "p5_pinn_3d"}
    for tag, arm in arms.items():
        recs = [{**_rec(s_, 1, 1, 1.0, 1.0), "arm": arm} for s_ in range(3)]
        (tmp_path / f"p5_neural_{tag}_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = ph.audit_distance(str(tmp_path))
    assert out["variational"]["cells"] == 9 and out["strong_form"]["cells"] == 3
    assert out["unreported_arms_left_out"]["cells"] == 6
    assert ph.reported({"arm": arms["o"]}) and not ph.reported({"arm": arms["a"]})


def test_audit_distance_leaves_out_the_later_sector_and_joint_runs(tmp_path):
    """Note S4의 수는 뒤의 계열·공동 부분공간 실험(E35–E39)을 뺀 것이다. 그 기록이 같은 폴더에 더해져도 세지 않는다."""
    import json
    for tag in ("e31_lb04_fp", "e33_bi_orth_mc", "e35_lb04_s6_m", "e36_lb04_m1", "e37_lb04_joint", "e38_lb04_m1", "e39_lb04_m1ext"):
        recs = [{**_rec(s_, 1, 1, 1.0, 1.0), "arm": "p5_neural_3d[exact projection]"} for s_ in range(2)]
        (tmp_path / f"p5_neural_{tag}_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert ph.audit_distance(str(tmp_path))["variational"]["cells"] == 4


def test_the_committed_audit_distance_is_recomputed_from_the_committed_records():
    """데이터 폴더의 기록을 모두 훑는 판독이라 새 실행이 더해지면 조용히 낡는다. 본문 2.2절과 Note S4의 수(안정 7,199,
    10⁻³ 초과 190)가 지금 있는 기록에서 그대로 나와야 한다."""
    import json
    import os
    with open(os.path.join(ph.DATA_DIR, ph.OUT), encoding="utf-8") as f:
        committed = json.load(f)["audit_distance"]
    again = ph.audit_distance()
    assert (again["variational"]["stable"], again["variational"]["stable_above"]["0.001"]) == (7199, 190)
    assert json.loads(json.dumps(again)) == committed


def test_repeat_rows_keep_only_the_seeds_whose_earlier_stages_all_came_from_the_repeated_path():
    """재표본 구성의 되풀이(1회차 원좌표 경로): 앞 단계가 모두 그 경로인 시드만 같은 계산의 되풀이다. 시드 1은 단계 2에서
    정규화 경로를 골랐으므로 단계 3을 세지 않는다."""
    orig = {s: {k: _rec(s, k, k, 1.0, float(k)) for k in (1, 2, 3)} for s in (0, 1)}
    again = {2: {0: _rec(0, 2, 2, 1.0, 2.002), 1: _rec(1, 2, 2, 1.0, 2.0)},
             3: {0: _rec(0, 3, 4, 1.0, 4.0), 1: _rec(1, 3, 3, 1.0, 3.0)}}
    choice = {1: {0: "first", 1: "first"}, 2: {0: "first", 1: "norm"}, 3: {0: "first", 1: "first"}}
    rows = ph.repeat_rows("x", orig, again, choice, stages=(2, 3))
    assert [(r["stage"], r["seed"]) for r in rows] == [(2, 0), (2, 1), (3, 0)]
    c = ph.repeat_counts(rows, tol=1.5e-2)
    assert (c["compared"], c["within"], c["beyond"], c["beyond_reclassified"]) == (3, 2, 1, 1)
    assert c["largest_within"] == pytest.approx(1e-3)
    assert [(r["stage"], r["seed"]) for r in c["exceptions"]] == [(3, 0)]


def test_repeats_of_the_resampled_configuration_match_section_2_3_and_note_s6():
    """2.3절·Note S6(r9.10): 네 구조의 단계 2–6에서 237개 가운데 231개가 상대 1.5 × 10⁻² 안이고, 벗어난 여섯(3.6–74%) 가운데
    다섯이 정확·부정확이 바뀌었다. 양단 고정 블록 단계 3의 시드 0은 두 실행 모두 부정확하다(모드 3의 고유값 오차 → 모드 4)."""
    out = ph.repeat_differences(ph.DATA_DIR)
    c = out["total"]
    assert (c["compared"], c["within"], c["beyond"], c["beyond_reclassified"]) == (237, 231, 6, 5)
    assert c["largest_within"] == pytest.approx(0.0141, abs=5e-5)
    got = {(r["structure"], r["stage"], r["seed"]): round(r["rel"], 3) for r in c["exceptions"]}
    assert got == {("cc", 3, 0): 0.689, ("cc", 3, 11): 0.076, ("cc", 3, 19): 0.739, ("cc", 4, 19): 0.427,
                   ("lb04", 4, 5): 0.036, ("lb04", 4, 19): 0.062}
    same = [r for r in c["exceptions"] if r["accurate_original"] == r["accurate_repeat"]]
    assert [(r["structure"], r["stage"], r["seed"], r["accurate_repeat"]) for r in same] == [("cc", 3, 0, False)]
    # r9.11 재점검: 되풀이의 조건 — 노드, 다른 시드의 저장 함수 — 과 정확 칸의 합
    assert (c["accurate_original"], c["accurate_repeat"]) == (196, 197)
    assert (c["same_node"]["compared"], c["same_node"]["beyond"]) == (109, 0)
    assert c["same_node"]["largest"] == pytest.approx(0.0108, abs=5e-5)
    assert (c["other_node"]["compared"], c["other_node"]["beyond"]) == (128, 6)
    assert len(out["runs"]) == 17
    alone = {(r["structure"], r["stage"]): f'{r["largest"]:.1e}' for r in out["runs"] if r["others_changed"] == 0}
    assert alone == {("cc", 2): "2.0e-03", ("lb04", 2): "8.8e-16"}


def test_repeat_rows_say_which_node_and_how_many_other_seeds_changed():
    """2.3절 재점검(r9.11): 되풀이한 단계마다 원 실행과 같은 노드였는지와, 앞 단계가 다른 경로에서 온 시드의 수를 남긴다."""
    orig = {s: {k: _rec(s, k, k, 1.0, float(k)) for k in (1, 2, 3)} for s in (0, 1)}
    again = {2: {0: _rec(0, 2, 2, 1.0, 2.002), 1: _rec(1, 2, 2, 1.0, 2.0)},
             3: {0: _rec(0, 3, 4, 1.0, 4.0), 1: _rec(1, 3, 3, 1.0, 3.0)}}
    choice = {1: {0: "first", 1: "first"}, 2: {0: "first", 1: "norm"}, 3: {0: "first", 1: "first"}}
    rows = ph.repeat_rows("x", orig, again, choice, stages=(2, 3), same_node={2: True, 3: False})
    assert [(r["stage"], r["seed"], r["same_node"], r["others_changed"]) for r in rows] \
        == [(2, 0, True, 0), (2, 1, True, 0), (3, 0, False, 1)]
    c = ph.repeat_counts(rows, tol=1.5e-2)
    assert (c["accurate_original"], c["accurate_repeat"]) == (3, 2)
    assert (c["same_node"]["compared"], c["same_node"]["beyond"]) == (2, 0)
    assert (c["other_node"]["compared"], c["other_node"]["beyond"]) == (1, 1)
    assert c["other_node"]["largest"] == pytest.approx(1 / 3)


def test_rerun_counts_ask_for_bitwise_eigenvalues_and_refuse_different_cells():
    """마지막 비트가 다르면 비트 일치로 세지 않는다. 칸이 서로 다르면 같은 실행이 아니므로 거부한다."""
    a = {(0, 1): _rec(0, 1, 1, 1.0, 1.0), (1, 1): _rec(1, 1, 1, 1.0, 1.0)}
    b = {(0, 1): _rec(0, 1, 1, 0.75, 1.0, outcome="spurious"), (1, 1): _rec(1, 1, 1, 1.0, math.nextafter(1.0, 2.0))}
    c = ph.rerun_counts(a, b)
    assert (c["cells"], c["bitwise"], c["same_outcome"]) == (2, 1, 1)
    assert c["largest"] == pytest.approx(2.2e-16, rel=0.02)
    assert c["largest_mac"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        ph.rerun_counts(a, {(0, 1): b[(0, 1)]})


def test_reruns_with_unchanged_settings_match_section_2_3_and_table_s21():
    """2.3절·표 S21(r9.11): 학습 설정을 그대로 두고 다시 띄운 실행의 고유값 1,200개 — 여섯 단계 전체 1,080, 중단된 실행의 단계 1
    40, 단계적 배분의 단일 단계 80 — 가 모두 비트까지 같다. 단일 단계 20개는 다른 노드에서 돌았다."""
    out = ph.reruns(ph.DATA_DIR)
    got = {k: (v["cells"], v["bitwise"], v["same_outcome"], v["other_node"]) for k, v in out["kinds"].items()}
    assert got == {"complete": (1080, 1080, 1080, 0), "interrupted": (40, 40, 40, 0), "single_stage": (80, 80, 80, 20)}
    assert {k: f'{v["largest_mac"]:.1e}' for k, v in out["kinds"].items()} \
        == {"complete": "5.6e-13", "interrupted": "6.7e-16", "single_stage": "1.3e-14"}
    assert (out["total"]["cells"], out["total"]["bitwise"], out["total"]["other_node"]) == (1200, 1200, 20)


def test_reruns_refuse_runs_whose_training_settings_differ():
    """같은 실행이라는 말은 manifest의 학습 설정이 같을 때만 쓴다 — 감사 격자가 다른 쌍은 되지만 반복 수가 다른 쌍은 안 된다."""
    load = lambda t: ph._run_manifest(ph.DATA_DIR, t)
    assert ph.training_settings(load("v2")) == ph.training_settings(load("e14base"))
    assert ph.training_settings(load("v2")) != ph.training_settings(load("e2_qr"))         # 40,000회
    assert ph.training_settings(load("e30_cc_r1_s3_first")) != ph.training_settings(load("e30_cc_r1_s3_norm"))


def test_stage_1_is_bitwise_identical_on_the_two_nodes():
    """단계 1은 저장 함수·사영과 무관하다. 사영이나 저장 규칙만 다른 실행이 두 노드에서 돈 일곱 설정에서 20시드가 모두 같다."""
    out = ph.stage1_on_both_nodes(ph.DATA_DIR)
    assert (out["settings"], out["cells"], out["bitwise"]) == (7, 140, 140)


def test_the_kernel_names_the_node_only_after_the_upgrade_of_dgx01():
    """dgx01의 커널은 2026-09-12 정전 뒤 재부팅에서 1021 → 1026으로 올라갔다. 그전 실행은 커널로 노드를 가릴 수 없다 — `e2_diagonal`은
    커널이 1021이지만 dgx01에서 돌았다. arm별 노드가 적힌 본실험(v2)만 읽는다."""
    node = lambda t, *a: ph._node(ph._run_manifest(ph.DATA_DIR, t), *a)
    assert (node("e14base"), node("e6_budget_ladder")) == ("dgx01", "dgx02")
    assert (node("v2", "diagonal", "resampled"), node("v2", "qr", "resampled")) == ("dgx01", "dgx02")
    with pytest.raises(ValueError):
        node("e2_diagonal")
    with pytest.raises(ValueError):
        node("v2")


def test_changing_only_the_process_order_changes_accuracy_in_the_initial_configuration():
    """2.3절·표 S21(r9.11): 기준 상자 초기 구성의 정확 사영을 한 프로세스의 둘째로 학습한 실행(E7-a)과 따로 학습한 실행(E5)은 학습 설정이
    같다. 공통 격자 (80, 40, 30)에서 다시 채점하면 120칸 가운데 43칸의 정확 판정이 다르고(정확 67, 74), Λ가 1.5 % 안인 칸은 45개다.
    E5의 단계 1은 첫째로 돈 대각 arm과 비트까지 같으므로 차이는 순서뿐이다."""
    out = ph.order_change(ph.DATA_DIR)
    assert (out["cells"], out["changed"], out["accurate_second"], out["accurate_alone"]) == (120, 43, 67, 74)
    assert (out["within"], out["same_training_quotient"]) == (45, 0)
    assert out["stage1_same_as_first_arm"] == 20
    assert out["changed_by_the_common_grid"] == 0


# ---- 8. 추가 L-bracket 세 형상의 참조(r9.13 보충 Note S10, 표 S30·S31)

def test_reference_extremes_name_the_mode_and_keep_the_modes_above_the_requested_ones_apart():
    """참조 파일의 worst_shape_cert는 요청 모드(1–6)만 본다. 경쟁 모드도 채점에 쓰이므로 그 위 모드의 극값을 따로 낸다."""
    lam = [1.0, 2.0, 2.2, 4.0]
    ref = {"dof_per_level": [1, 2, 3], "gaps": [b / a - 1 for a, b in zip(lam, lam[1:])],
           "modes": [{"mode": i + 1, "increment": a, "shape_cert": c}
                     for i, (a, c) in enumerate(zip([1e-4, 9e-4, 2e-4, 5e-4], [0.9999, 0.99995, 0.9992, 0.9998]))]}
    out = ph.reference_extremes(ref, n_requested=2)
    assert out["increment"] == {"requested": {"value": 9e-4, "mode": 2}, "above": {"value": 5e-4, "mode": 4}}
    assert out["shape_cert"] == {"requested": {"value": 0.9999, "mode": 1}, "above": {"value": 0.9992, "mode": 3}}
    assert out["gap"]["modes"] == [2, 3] and out["gap"]["value"] == pytest.approx(0.1)


def test_identification_reports_the_weakest_match_and_a_parity_against_the_matched_mode():
    recs = [{"best_ref_mode": 1, "mac_ref": [0.99, 0.0], "parity": -1.0},
            {"best_ref_mode": 2, "mac_ref": [0.02, 0.97], "parity": -0.9}]
    assert ph.identification(recs, "-+") == {"outputs": 2, "lowest_mac": 0.97, "matched": {1: 1, 2: 1},
                                             "parity_against_the_mode": 1}


def test_the_selection_rule_needs_a_minus_mode_6_and_a_plus_mode_within_a_quarter_above_it():
    lam = [1, 2, 3, 4, 5, 10, 11, 12.4, 20, 30]
    par = [-1, 1, -1, 1, -1, -1, -1, 1, 1, -1]
    assert ph.gap_to_the_lowest_plus_mode(lam, par) == pytest.approx(0.24)
    assert ph.gap_to_the_lowest_plus_mode(lam, [-1] * 10) is None
    row = lambda a, lam, par: {"a": a, "h": 0.1, "lam": lam, "parity": par}
    far, plus6 = [*lam[:7], 12.6, 20, 30], [*par[:5], 1, *par[6:]]
    rows = [row(0.1, lam, par), row(0.2, far, par), row(0.3, lam, plus6), row(0.4, lam, [-1] * 10)]
    assert ph.selected_by_the_e36_rule(rows) == [(0.1, 0.1)]


def test_note_s10_values_come_out_of_the_committed_records():
    out = ph.additional_references(ph.DATA_DIR)
    assert list(out) == ["lb045", "lb055h12", "lb060h12"]
    col = lambda f: [f(v) for v in out.values()]
    assert col(lambda v: v["dof"]) == [[7830, 53244, 390456], [8370, 56916, 417384], [8640, 58752, 430848]]
    ext = lambda key, part: col(lambda v: (v[key][part]["value"], v[key][part]["mode"]))
    assert ext("increment", "requested") == [(pytest.approx(2.53e-3, rel=5e-3), 4), (pytest.approx(2.58e-3, rel=5e-3), 4), (pytest.approx(2.56e-3, rel=5e-3), 4)]
    assert ext("increment", "above") == [(pytest.approx(1.43e-3, rel=5e-3), 8), (pytest.approx(1.16e-3, rel=5e-3), 7), (pytest.approx(7.61e-4, rel=5e-3), 7)]
    assert ext("shape_cert", "requested") == [(pytest.approx(0.9999949, abs=5e-8), 6), (pytest.approx(0.9997863, abs=5e-8), 6), (pytest.approx(0.9999356, abs=5e-8), 6)]
    assert ext("shape_cert", "above") == [(pytest.approx(0.9997852, abs=5e-8), 10), (pytest.approx(0.9997630, abs=5e-8), 8), (pytest.approx(0.9999225, abs=5e-8), 8)]
    assert col(lambda v: (v["gap"]["value"], v["gap"]["modes"])) == [(pytest.approx(0.01166, abs=5e-6), [7, 8]), (pytest.approx(0.06297, abs=5e-6), [7, 8]),
                                                                     (pytest.approx(0.03570, abs=5e-6), [7, 8])]
    assert all(v["monotone"] == 10 and v["levels_agree"] for v in out.values())
    assert col(lambda v: v["audit_grid"]) == [[36, 12, 12]] * 3
    assert col(lambda v: v["points"]) == [{"sequential": 1249, "joint": 1249, "sector": 1250}, {"sequential": 1318, "joint": 1318, "sector": 1318},
                                          {"sequential": 1347, "joint": 1347, "sector": 1348}]


def test_every_output_on_the_additional_brackets_matches_a_mode_below_ten_and_its_sector():
    out = ph.additional_references(ph.DATA_DIR)
    idn = [v["identification"] for v in out.values()]
    assert [i["outputs"] for i in idn] == [200, 270, 200]
    assert min(i["lowest_mac"] for i in idn) == pytest.approx(0.97783, abs=5e-6)
    assert sum(i["parity_against_the_mode"] for i in idn) == 0
    assert [max(i["matched"]) for i in idn] == [9, 7, 7] and idn[0]["matched"][9] == 2
    assert [v["sequential_stage6"] for v in out.values()] == [{8: 10}, {7: 10}, {6: 9, 7: 1}]
    assert [v["joint_rank6"] for v in out.values()] == [{8: 10}, {7: 10}, {6: 10}]


@pytest.mark.parametrize("structure", ["lb045", "lb055h12", "lb060h12"])
def test_the_finite_element_modes_of_the_additional_brackets_have_an_exact_parity(structure):
    """계열은 FEM 모드에서 직접 잰다 — 가장 성긴 단계에서도 |p| = 1이고 부호가 표 S31과 같다."""
    par = ph.fem_parity(*ph.solve_l_bracket(structure, (20, 4, 2)))
    assert max(abs(abs(p) - 1) for p in par) < 1e-10
    assert ph.sector_string(par) == ph.ADDITIONAL_SECTORS[structure]


def test_note_s10_columns_of_the_held_out_geometries_come_out_of_the_committed_records():
    out = ph.held_out_references(ph.DATA_DIR)
    assert list(out) == ["lb04", "cc07"]
    lb, cc = out.values()
    assert [(v["arm"], v["thickness"]) for v in (lb, cc)] == [(0.40, 0.10), (None, 0.07)]
    assert [v["dof"] for v in (lb, cc)] == [[7560, 51408, 376992], [3105, 21573, 159885]]
    ext = lambda v, key: [(v[key][p]["value"], v[key][p]["mode"]) for p in ("requested", "above")]
    assert ext(lb, "increment") == [(pytest.approx(2.435e-3, rel=5e-4), 4), (pytest.approx(1.351e-3, rel=5e-4), 7)]
    assert ext(cc, "increment") == [(pytest.approx(1.169e-3, rel=5e-4), 1), (pytest.approx(6.087e-4, rel=5e-4), 9)]
    assert ext(lb, "shape_cert") == [(pytest.approx(0.9999840, abs=5e-8), 6), (pytest.approx(0.9999114, abs=5e-8), 7)]
    assert ext(cc, "shape_cert") == [(pytest.approx(0.9999313, abs=5e-8), 5), (pytest.approx(0.9998229, abs=5e-8), 9)]
    assert [(v["gap"]["value"], v["gap"]["modes"]) for v in (lb, cc)] == [(pytest.approx(0.02941, abs=5e-6), [6, 7]), (pytest.approx(0.05599, abs=5e-6), [6, 7])]
    assert all(v["monotone"] == 10 and v["levels_agree"] for v in (lb, cc))


def test_the_held_out_block_was_shape_certified_on_another_grid_than_its_audit_grid():
    """두께 0.07 블록의 형상 일치도는 기본 인증 격자에서 쟀다 — 표 S30의 주가 이것을 따로 적는다."""
    lb, cc = ph.held_out_references(ph.DATA_DIR).values()
    assert (lb["audit_grid"], lb["shape_grid"]) == ([42, 12, 12], [42, 12, 12])
    assert (cc["audit_grid"], cc["shape_grid"]) == ([30, 15, 12], [16, 8, 8])
    assert lb["points"] == {"sequential": 1210, "joint": 1210, "sector": 1210} and cc["points"] == {"sequential": 1134}


def test_a_reference_column_refuses_runs_scored_on_different_grids_or_another_level():
    ref = {"geometry": {"h": 0.1, "a": 0.4}, "ladder": [[1, 1, 1], [2, 2, 2]], "cert_grid": [4, 4, 4], "dof_per_level": [1, 2], "gaps": [0.5],
           "clusters_consistent_across_levels": True,
           "modes": [{"mode": i, "increment": 1e-3, "shape_cert": 0.9999, "monotone": True, "order": 1.0} for i in range(1, 11)]}
    run = lambda grid=(4, 4, 4), level=(2, 2, 2): {"audit_grid": list(grid), "reference_level": list(level), "mc_points": 8}
    assert ph.reference_column(ref, {"sequential": run(), "joint": run()})["audit_grid"] == [4, 4, 4]
    for bad in (run(grid=(5, 4, 4)), run(level=(1, 1, 1))):
        with pytest.raises(ValueError):
            ph.reference_column(ref, {"sequential": run(), "joint": bad})


def test_the_first_audit_grid_that_passes_on_the_held_out_bracket_is_42_points_per_unit_length():
    from eigen_benchmark.drivers import run_p5_neural as run
    err = [ph.audit_worst_error((n, 12, 12), run.E31_GEOMETRY["lb04"]) for n in (24, 30, 36, 42)]
    assert err[0] == pytest.approx(1.8e-2, rel=0.03) and err[2] == pytest.approx(4.4e-6, rel=0.02) and err[3] == pytest.approx(4.6e-8, rel=0.02)
    assert [e <= 1e-6 for e in err] == [False, False, False, True]
    assert ph.audit_worst_error((30, 15, 12), run.E31_GEOMETRY["cc07"]) < 1e-11


def test_the_finite_element_modes_of_the_held_out_bracket_have_the_sectors_registered_with_e35():
    par = ph.fem_parity(*ph.solve_l_bracket((0.40, 0.10), (20, 4, 2)))
    assert max(abs(abs(p) - 1) for p in par) < 1e-10
    assert ph.sector_string(par) == ph.HELD_OUT_SECTORS["lb04"] == "-+-+--+-+-"
