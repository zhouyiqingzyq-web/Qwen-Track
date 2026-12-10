"""Compare qhst_ope_v1 result summaries from the same manifest and protocol."""

import argparse
import json
import math
from pathlib import Path


def load_result(spec):
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=metrics.json, got {spec}")
    label, path = spec.split("=", 1)
    if not label:
        raise ValueError("Result label must not be empty")
    data = json.loads(Path(path).read_text())
    for key in ("protocol", "manifest_sha256", "overall", "domains", "sequences"):
        if key not in data:
            raise ValueError(f"{path}: missing {key}")
    for scope in [data["overall"], *data["domains"].values()]:
        if not all(key in scope and isinstance(scope[key], (int, float))
                   and math.isfinite(scope[key]) for key in ("auc", "dp20", "fps")):
            raise ValueError(f"{path}: invalid AUC/DP20/FPS metrics")
        if not 0 <= scope["auc"] <= 1 or not 0 <= scope["dp20"] <= 1 or scope["fps"] < 0:
            raise ValueError(f"{path}: metrics outside valid range")
    return label, data


def compare(specs):
    results = dict(load_result(spec) for spec in specs)
    if len(results) != len(specs):
        raise ValueError("Result labels must be unique")
    first = next(iter(results.values()))
    for label, result in results.items():
        if result["protocol"] != first["protocol"] or result["manifest_sha256"] != first["manifest_sha256"]:
            raise ValueError(f"{label}: protocol or manifest fingerprint differs; comparisons require the same evaluation set")
        if set(result["domains"]) != set(first["domains"]):
            raise ValueError(f"{label}: evaluated domains differ")
        if {item["name"] for item in result["sequences"]} != {item["name"] for item in first["sequences"]}:
            raise ValueError(f"{label}: evaluated sequences differ")
    ranked = sorted(results, key=lambda label: results[label]["overall"]["auc"], reverse=True)
    return {"protocol": first["protocol"], "manifest_sha256": first["manifest_sha256"],
            "ranking_by_auc": ranked,
            "results": {label: {"overall": result["overall"], "domains": result["domains"]}
                        for label, result in results.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="One or more LABEL=path/to/metrics.json")
    parser.add_argument("--out", type=Path, help="Write comparison JSON")
    args = parser.parse_args(argv)
    summary = compare(args.results)
    print("label                 AUC     DP20      FPS")
    for label in summary["ranking_by_auc"]:
        scores = summary["results"][label]["overall"]
        print(f"{label:<20} {scores['auc']:.4f}  {scores['dp20']:.4f}  {scores['fps']:.2f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    main()
