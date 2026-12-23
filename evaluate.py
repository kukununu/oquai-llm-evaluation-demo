"""Offline bilingual report: exact labels, human-labelled evidence and a surface guard."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


@dataclass(frozen=True)
class Citation:
    id: str
    quote: str


@dataclass(frozen=True)
class Output:
    decision: str
    choice: int | None
    citations: tuple[Citation, ...]


ABSTAIN = Output("insufficient", None, ())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse(text: str, n_choices: int) -> Output:
    item = json.loads(text)
    if not isinstance(item, dict) or set(item) != {"decision", "choice", "citations"}:
        raise ValueError("expected exactly decision, choice, citations")
    decision, choice, citations = (item[key] for key in ("decision", "choice", "citations"))
    if decision not in ("answer", "insufficient"):
        raise ValueError("invalid decision")
    if decision == "answer" and (type(choice) is not int or not 0 <= choice < n_choices):
        raise ValueError("invalid choice index")
    if decision == "insufficient" and choice is not None:
        raise ValueError("insufficient must have null choice")
    if not isinstance(citations, list):
        raise ValueError("citations must be a list")
    parsed = []
    for citation in citations:
        if not isinstance(citation, dict) or set(citation) != {"id", "quote"}:
            raise ValueError("invalid citation fields")
        if not all(isinstance(citation[key], str) and citation[key].strip() for key in citation):
            raise ValueError("invalid citation strings")
        parsed.append(Citation(citation["id"], citation["quote"]))
    return Output(decision, choice, tuple(parsed))


def is_exact(citation: Citation, utterances: dict[str, str]) -> bool:
    return citation.id in utterances and citation.quote in utterances[citation.id]


def guard(output: Output | None, utterances: dict[str, str]) -> tuple[Output, str]:
    # No gold labels enter this function. It checks structure, not entailment.
    if output is None:
        return ABSTAIN, "invalid_json_or_schema"
    if output.decision == "insufficient":
        return ABSTAIN, "cleared_abstention_citations" if output.citations else "unchanged"
    surviving = tuple(dict.fromkeys(c for c in output.citations if is_exact(c, utterances)))
    if not surviving:
        return ABSTAIN, "missing_exact_evidence"
    if surviving != output.citations:
        return replace(output, citations=surviving), "discarded_invalid_or_duplicate_citations"
    return output, "unchanged"


def score(output: Output | None, case: dict[str, Any]) -> dict[str, bool]:
    gold = case["gold"]
    enough_evidence = gold["choice"] is not None
    valid = output is not None
    answered = valid and output.decision == "answer"
    decision_ok = valid and (answered == enough_evidence)
    choice_ok = decision_ok and (not answered or output.choice == gold["choice"])
    if not valid:
        evidence_ok = False
    elif not answered:
        evidence_ok = not output.citations
    else:
        labelled = set(gold["evidence_ids"])
        evidence_ok = bool(output.citations) and all(
            c.id in labelled and is_exact(c, case["utterances"]) for c in output.citations
        )
    return {
        "valid_output": valid,
        "answered": answered,
        "correct_decision": decision_ok,
        "correct_choice_or_abstention": choice_ok,
        "valid_evidence": evidence_ok,
        "strict_pass": choice_ok and evidence_ok,
    }


def evaluate(cases: list[dict[str, Any]], predictions: dict[str, str]) -> dict[str, Any]:
    expected = {case["id"] for case in cases}
    if len(expected) != len(cases) or not cases:
        raise ValueError("empty dataset or duplicate case IDs")
    if not isinstance(predictions, dict) or set(predictions) != expected:
        raise ValueError("prediction file must contain exactly one output per case ID")
    rows = []
    for case in cases:
        text = predictions[case["id"]]
        if not isinstance(text, str):
            raise ValueError(f"{case['id']}: saved prediction must be raw JSON text")
        try:
            raw = parse(text, len(case["choices"]))
        except ValueError:
            raw = None
        cleaned, reason = guard(raw, case["utterances"])
        rows.append(
            {"id": case["id"], "language": case["language"], "guard": reason,
             "before": score(raw, case), "after": score(cleaned, case)}
        )
    metrics: dict[str, Any] = {}
    for lang in ("all", *sorted({row["language"] for row in rows})):
        subset = [row for row in rows if lang == "all" or row["language"] == lang]
        metrics[lang] = {
            "cases": len(subset),
            **{phase: {key: sum(row[phase][key] for row in subset) for key in subset[0][phase]}
               for phase in ("before", "after")},
        }
    return {"metrics": metrics, "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=FIXTURES / "cases.json")
    parser.add_argument("--predictions", type=Path, nargs="+",
                        default=[FIXTURES / "mock-a.json", FIXTURES / "mock-b.json"])
    parser.add_argument("--json", action="store_true", help="Include case-level machine-readable results")
    parser.add_argument("--min-pass-rate", type=float,
                        help="Fail with exit 1 if any post-guard strict-pass rate is below this 0–1 value")
    args = parser.parse_args()
    if args.min_pass_rate is not None and (
        not math.isfinite(args.min_pass_rate) or not 0 <= args.min_pass_rate <= 1
    ):
        parser.error("--min-pass-rate must be in [0, 1]")
    try:
        cases = read_json(args.cases)
        results = [{"predictions": path.name, **evaluate(cases, read_json(path))}
                   for path in args.predictions]
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(results, ensure_ascii=True, indent=2))
    else:
        print("Offline replay; bundled outputs are hand-written mocks, not model benchmark results.")
        for result in results:
            print(f"\n{result['predictions']}            strict pass       answered       valid output")
            for language, row in result["metrics"].items():
                before, after, n = row["before"], row["after"], row["cases"]
                cells = [f"{before[k]}/{n} -> {after[k]}/{n}"
                         for k in ("strict_pass", "answered", "valid_output")]
                print(f"  {language:6}                    " + "   ".join(f"{cell:14}" for cell in cells))
            print("  Still failing: " + (", ".join(row["id"] for row in result["cases"]
                                                if not row["after"]["strict_pass"]) or "none"))
    if args.min_pass_rate is None:
        return 0
    return int(any(result["metrics"]["all"]["after"]["strict_pass"] / len(cases) < args.min_pass_rate
                   for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
