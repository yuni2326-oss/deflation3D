"""등록 표 — 자료보다 먼저 버전 관리에 넣은 판정과 예측. 표는 `p5_registry.csv`에 손으로 적었고(E1–E39, 행마다 등록 날짜와 커밋),
이 모듈은 읽고 세고, 읽기용 문서 `docs/paper4-p5/registry.md`를 표에서 만든다. 수는 `tests/test_p5_registry.py`가 커밋된 통계와 판정 파일에
대고 확인한다.

    python -m eigen_benchmark.drivers.p5_registry
"""
from __future__ import annotations

import csv
import os
import re

from .p5_stats import DATA_DIR

NAME = "p5_registry.csv"
OUT_MD = os.path.join("docs", "paper4-p5", "registry.md")
COUNTS = ("counted", "held", "missed", "other")
GROUPS = ("E1-E21", "E23-E33", "E35", "E36", "E37", "E38", "E39")

HEAD = """# Registry of prespecified judgments

Each row is a comparison whose quantity, decision rule and prediction were committed to version control before
the data that decide it were generated. The same table is in `docs/_generated/data/paper4/p5_registry.csv`;
`python -m eigen_benchmark.drivers.p5_registry` writes this page from it.

## How to read it

- **Registered** gives the date (UTC+9) and the commit of the first version of the registration in the authors'
  development repository, which is not public. The run manifests carry commits of the same repository
  (`launch.git_sha`).
- **Rules.** For a contrast "a minus b" the rules read its 95% seed-cluster bootstrap interval: rule 1, above zero;
  rule 2, including zero; rule 3, below zero. The registrations of E1 to E12, E17 and E21f had rules of their own,
  which the row spells out. "Count, no rule" marks a predicted count without a decision rule. An interval after a
  count is a 95% Wilson interval.
- **Outcome** compares the result with the prediction. A judgment that held can have a numerical sub-prediction that
  failed; the text in parentheses says so. "Mixed" means that the outcome differs between geometries. From E35 on, a
  prediction is counted once for each geometry it was made for, and the count is given. Results for several
  geometries follow this order unless the row names them: held-out L-bracket, L-bracket, and the new L-brackets with
  arms 0.45, 0.55 and 0.60.
- **Not listed** are the judgments on arms that the study does not report (the diagonal subtraction of raw stored
  outputs and its variants) and the predictions recorded with post hoc analyses (E31r, E31p and E31q).
- *Accurate*, *correct*, *ladder-stable* and *complete* are defined in the README. The article uses other names for
  some conditions:

| Here | In the article |
|---|---|
| baseline block | cantilever block |
| original setting | initial configuration |
| first pass | resampled configuration |
| exact projection | projection in the current quadrature |
| storage practice | orthogonalization at storage |
| ladder-stable | refinement-stable |
| E36; E38 | sector frontier SF; SF-2B |
"""
TITLES = (("E1–E21: energy integration, deflation and optimization", ("E1-E21",)),
          ("E23–E33 and B3: re-solves, staged allocation, held-out geometries and the residual-mass index", ("E23-E33",)),
          ("E35–E39: reflection sectors, joint subspace and follow-ups", ("E35", "E36", "E37", "E38", "E39")))


def read(data_dir: str = DATA_DIR) -> list:
    with open(os.path.join(data_dir, NAME), encoding="utf-8", newline="") as f:
        return [{**r, **{k: int(r[k]) for k in COUNTS}} for r in csv.DictReader(f)]


def group_of(row: dict) -> str:
    n = 31 if row["id"].startswith("B3") else int(re.match(r"E(\d+)", row["id"])[1])
    return "E1-E21" if n <= 21 else "E23-E33" if n <= 33 else f"E{n}"


def totals(rows: list) -> dict:
    """묶음마다 센 판정·예측의 수와 맞은 것, 빗나간 것, 그 밖(미결·예측 없음·부분)."""
    return {g: {k: sum(r[k] for r in rows if group_of(r) == g) for k in COUNTS} for g in GROUPS}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _outcome(r: dict) -> str:
    s = r["outcome"]
    if r["counted"] > 1:
        s += f", {r['held']} of {r['counted']}"
    return s + (f" ({r['note']})" if r["note"] else "")


def to_markdown(rows: list) -> str:
    out = [HEAD, "## Totals\n", "| Experiments | Counted | Held | Missed | Unresolved, without a prediction, or held in part |", "|---|---|---|---|---|"]
    out += [f"| {g.replace('-', '–')} | " + " | ".join(str(t[k]) for k in COUNTS) + " |" for g, t in totals(rows).items()]
    for title, groups in TITLES:
        out += [f"\n## {title}\n", "| ID | Registered | Topic | Quantity | Prediction | Result | Verdict | Outcome |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if group_of(r) in groups:
                cells = (r["id"], f"{r['registered']} `{r['commit']}`", r["topic"], r["quantity"], r["prediction"], r["result"], r["verdict"] or "—", _outcome(r))
                out.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(out) + "\n"


def main(data_dir: str = DATA_DIR, out: str = OUT_MD) -> str:
    text = to_markdown(read(data_dir))
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    main()
