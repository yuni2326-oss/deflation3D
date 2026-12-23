"""등록 표(`p5_registry.csv`) — 원고가 적은 집계, 커밋된 판정 파일의 수, 등록이 실행보다 앞선 것을 확인한다."""
import json
import os
import re
from datetime import datetime, timedelta

import pytest

from eigen_benchmark import metrics as mt
from eigen_benchmark.drivers import p5_registry as reg

D = reg.DATA_DIR
ROWS = reg.read()
BY = {r["id"]: r for r in ROWS}


def _json(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return json.load(f)


def _ints(text):
    return [int(x) for x in re.findall(r"\d+", text)]


def test_the_totals_are_those_of_notes_s7_to_s9():
    """Note S7: 앞 30건 가운데 17건, 뒤 58건 가운데 50건. S8: E35 20/20, E36 17/22, E37 비용 3/3, E38 11/18(빗나감 4, 부분 3). S9: E39 7/10."""
    t = reg.totals(ROWS)
    assert t["E1-E21"] == {"counted": 30, "held": 17, "missed": 9, "other": 4}
    assert t["E23-E33"] == {"counted": 58, "held": 50, "missed": 7, "other": 1}
    assert t["E35"] == {"counted": 20, "held": 20, "missed": 0, "other": 0}
    assert t["E36"] == {"counted": 22, "held": 17, "missed": 5, "other": 0}
    assert t["E37"] == {"counted": 3, "held": 3, "missed": 0, "other": 0}
    assert t["E38"] == {"counted": 18, "held": 11, "missed": 4, "other": 3}
    assert t["E39"] == {"counted": 10, "held": 7, "missed": 2, "other": 1}


def test_every_row_is_complete_and_its_counts_fit_its_outcome():
    assert len(BY) == len(ROWS)
    for r in ROWS:
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", r["registered"]) and re.fullmatch(r"[0-9a-f]{7}", r["commit"]), r["id"]
        assert r["topic"] and r["quantity"] and r["prediction"] and r["result"] and r["outcome"], r["id"]
        n, h, m, o = (r[k] for k in ("counted", "held", "missed", "other"))
        assert n == h + m + o, r["id"]
        want = {"held": h == n, "missed": m == n, "unresolved": o == n, "no prediction": o == n, "held in part": o == n,
                "mixed": 0 < h < n, "not scored": n == 0}
        assert want[r["outcome"]], r["id"]


def test_six_later_judgments_held_with_a_failed_sub_prediction():
    """Note S7: 맞은 뒤 판정 가운데 여섯은 수치 하위 예측이 빗나갔고(비고에 적음), 강형식 대비 하나는 근거가 맞지 않았다."""
    later = [r for r in ROWS if reg.group_of(r) == "E23-E33" and r["outcome"] == "held"]
    assert [r["id"] for r in later if "missed" in r["note"]] == ["E26b-v", "E26d-c", "E26e-cc3", "E30-nr", "E32-T", "E32-C"]
    assert [r["id"] for r in later if "rationale" in r["note"]] == ["E24-A"]


def _triples(x, out):
    if isinstance(x, dict):
        for v in x.values():
            _triples(v, out)
    elif isinstance(x, list):
        if len(x) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            out.append(tuple(float(v) for v in x))
        for v in x:
            _triples(v, out)
    return out


NUM = r"[+−]?\d+(?:\.\d+)?"


def _near(text, value):
    """적힌 자릿수에서 반올림한 값과 같다(끝자리 5의 반올림 방향은 가리지 않는다)."""
    d = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text.replace("−", "-")) - value) <= 0.5 * 10 ** -d + 1e-9


def test_every_contrast_is_in_the_committed_statistics():
    """구간이 붙은 대비(E12–E33)는 `p5_stats.json`에, E33은 등록 판정의 출력에 있다."""
    pool = _triples(_json("p5_stats.json"), [])
    with open(os.path.join("docs", "paper4-p5", "e33", "judge_chain.txt"), encoding="utf-8") as f:
        pool += [tuple(float(v) for v in m) for m in re.findall(r"([+-]\d\.\d+) ([+-]\d\.\d+) ([+-]\d\.\d+)", f.read())]
    n = 0
    for r in ROWS:
        for d, lo, hi in re.findall(rf"({NUM}) \[({NUM}), ({NUM})\]", r["result"] + " " + r["note"]):
            if re.search(rf"(?:of \d+|[a-z;]),? \[{re.escape(lo)}", r["result"]):
                continue                                    # 비율의 Wilson 구간은 아래 시험이 본다
            n += 1
            assert any(_near(d, t[0]) and _near(lo, t[1]) and _near(hi, t[2]) for t in pool), (r["id"], d, lo, hi)
    assert n >= 50


def test_the_wilson_intervals_follow_from_the_counts():
    n = 0
    for r in ROWS:
        for k, m, lo, hi in re.findall(r"(\d+) of (\d+), \[(\d\.\d+), (\d\.\d+)\]", r["result"]):
            a, b = mt.wilson(int(k), int(m))
            assert _near(lo, a) and _near(hi, b), (r["id"], k, m)
            n += 1
    assert n == 8


def test_the_later_rows_repeat_the_verdict_files():
    """E35–E39의 수는 등록 함수가 쓴 판정 파일의 값이다(형상 순서: held-out L-bracket, L-bracket, 새 형상)."""
    e35, e35n5, e36, e37, e38, e39 = (_json(f"p5_{n}_summary.json") for n in ("e35", "e35", "e36", "e37", "e38", "e39"))
    e35n5 = _json("p5_e35_summary_n5.json")
    c = lambda d, s, k: d[s]["conditions"][k]  # noqa: E731
    assert _ints(BY["E35-pilot-m"]["result"]) == [v for s in ("lb04", "lb05") for v in (c(e35n5, s, "m")["accurate_stable"], 5)]
    assert _ints(BY["E35-m"]["result"]) == [v for s in ("lb04", "lb05") for v in (c(e35, s, "m")["accurate_stable"], 20)]
    assert [c(e35, s, "p")["best_ref_mode_counts"] for s in ("lb04", "lb05")] == [{"7": 20}, {"8": 20}]
    assert BY["E35-q"]["result"] == "; ".join(f"{c(e35, s, 'q')['accurate_stable']} of 20 and {c(e35, s, 'q')['parity_median']:.5f}" for s in ("lb04", "lb05"))
    assert [e35[s]["frontier"]["accurate_stable"] for s in ("lb04", "lb05")] == [20, 20]
    new = ("lb045", "lb055h12", "lb060h12")
    sf = {s: e36[s]["sf"] for s in e36}
    assert _ints(BY["E36-complete"]["result"])[:8] == [sf["lb04"]["complete_accurate_stable"], 20, sf["lb05"]["complete_accurate_stable"], 20,
                                                       *[sf[s]["complete_accurate_stable"] for s in new], 10]
    assert _ints(BY["E36-rank6"]["result"]) == [sf[s]["accurate_stable_by_position"]["6"] for s in new] + [10]
    ps = {s: e36[s]["ps"]["standard"] for s in new}
    assert _ints(BY["E36-ps"]["result"])[:6] == [v for s in new for v in (ps[s]["accurate_stable_by_position"]["6"], ps[s]["complete_accurate_stable"])]
    pair = {s: e36[s]["paired_complete"]["sf_vs_ps"] for s in new}
    assert _ints(BY["E36-paired"]["result"])[:3] == [pair[s]["first_only"] - pair[s]["second_only"] for s in new]
    assert all(v["trainings"] == 7 for v in sf.values())
    hours = lambda s, ps_: sum(v for k, v in e36[s]["gpu_seconds"].items() if k.endswith("_ps") is ps_)  # noqa: E731
    assert BY["E36-cost"]["result"] == "{:.2f}, {:.2f} and {:.2f}".format(*[hours(s, False) / hours(s, True) for s in new])
    assert BY["E37-cost"]["result"] == "{:.2f}, {:.2f} and {:.2f}".format(*[e37[s]["gpu_seconds"] / hours(s, True) for s in new])
    assert all(v["joint"]["complete_accurate_stable"] == 0 for v in e37.values())
    x = e38["shapes"]
    order = ("lb04", "lb05", "lb055h12")
    assert _ints(BY["E38-complete"]["result"]) == [x[s]["sf2b"]["complete_accurate_stable"] for s in order]
    assert _ints(BY["E38-rank6"]["result"]) == [x[s]["sf2b"]["accurate_stable_by_position"]["6"] for s in order]
    assert BY["E38-rank3"]["result"] == "{:.2f}%, {:.2f}% and {:.2f}%".format(*[100 * x[s]["prediction"]["position3_elam_median"] for s in order])
    assert _ints(BY["E38-cells"]["result"]) == [e38["decision"]["early_inaccurate"]["sf2b"], sum(x[s]["early"]["sf2b"]["cells"] for s in order)]
    cost = lambda s, e: sum(v for k, v in x[s]["gpu_seconds"].items() if k.startswith(e))  # noqa: E731
    assert BY["E38-cost"]["result"] == "{:.2f}, {:.2f} and {:.2f}".format(*[cost(s, "e38_") / cost(s, "e36_") for s in order])
    assert e38["decision"]["label"] == 3
    d = e39["decision"]
    assert _ints(BY["E39-ext-targets"]["result"]) == [d["ext"]["target_ok"], 4] and _ints(BY["E39-prop"]["result"]) == [d["prop"]["target_ok"], 4]
    te = {s: e39["shapes"][s]["ext"]["target_e"] for s in ("lb04", "lb05")}
    assert BY["E39-ext-estimate"]["result"] == "{:.2f}, {:.2f}, {:.2f} and {:.2f}%".format(*[100 * te[s][k][1] for s in ("lb04", "lb05") for k in ("12", "18")])
    assert (d["ext"]["label"], d["reinit"]["label"], d["prop"]["label"]) == (1, 1, 2)


@pytest.mark.parametrize("experiment, tags", [("E29", r"e29_"), ("E30", r"e30_"), ("E31", r"e31_(cc07|lb04)_"), ("B3", r"e31_b3_"), ("E32", r"e32_"), ("E33", r"e33_"),
                                              ("E35", r"e35_"), ("E36", r"e36_"), ("E37", r"e37_"), ("E38", r"e38_"), ("E39", r"e39_")])
def test_the_registration_precedes_the_first_launch(experiment, tags):
    """실행 manifest의 발행 시각(UTC)을 UTC+9로 옮긴 날짜가 등록 날짜보다 앞서지 않는다."""
    launches = []
    for f in os.listdir(D):
        m = re.match(rf"manifest_p5_neural_({tags}.*)\.json$", f)
        if m:
            t = (_json(f).get("launch") or {}).get("timestamp_utc")
            if t:
                launches.append(datetime.fromisoformat(t) + timedelta(hours=9))
    days = {r["registered"] for r in ROWS if r["id"].split("-")[0].rstrip("ab") == experiment}
    assert launches and len(days) == 1 and min(launches).strftime("%Y-%m-%d") >= days.pop()


def test_the_readable_registry_is_generated_from_the_table():
    with open(reg.OUT_MD, encoding="utf-8") as f:
        assert f.read() == reg.to_markdown(ROWS)
