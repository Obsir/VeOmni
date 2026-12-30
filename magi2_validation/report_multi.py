"""Compare native-dtype MAGI-2 trajectories locally with CPU PyTorch only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from train_multi import STEPS, VERSION, metric, mismatches


def subtract(after, before):
    assert after.keys() == before.keys()
    return {name: value.float() - before[name].float() for name, value in after.items()}


def route_counts(a, b, manifest):
    valid = manifest["valid"]
    selected = torch.tensor(manifest["active"])
    diff = mismatches(a, b)
    reordered = (a["routes"] != b["routes"]).any(-1) & ~diff
    items = []
    for t, h in diff[:valid].nonzero().tolist():
        items.append(
            dict(
                token=t,
                head=h,
                active=bool(selected[t]),
                ref_ids=a["routes"][t, h].tolist(),
                test_ids=b["routes"][t, h].tolist(),
                ref_gap=float(a["gap"][t, h]),
                test_gap=float(b["gap"][t, h]),
            )
        )
    return dict(
        valid_flips=int(diff[:valid].sum()),
        active_flips=int(diff[selected].sum()),
        valid_order_only=int(reordered[:valid].sum()),
        changes=items,
    )


def compare_signals(ref, current, grad_metric, manifest):
    active = torch.tensor(manifest["active"])
    row = dict(
        loss_ref=ref["loss"],
        loss_test=current["loss"],
        grad=grad_metric,
        pred=metric(ref["pred"], current["pred"]),
        active_pred=metric(ref["pred"][active], current["pred"][active]),
        dx=metric(ref["dx"], current["dx"]),
    )
    for key in ("loss", "audio", "video"):
        row[key + "_abs"] = abs(ref[key] - current[key])
    row.update(route_counts(ref, current, manifest))
    return row


def group_metrics(ref, test):
    groups = {}
    for name in ref:
        group = (
            "sinks"
            if name.endswith(".sinks")
            else "attention"
            if ".attention." in name
            else "router"
            if ".router." in name
            else "experts"
            if ".moe_mlp.W_" in name
            else "adapters"
            if "_adapter." in name
            else "other"
        )
        groups.setdefault(group, []).append(name)
    return {name: metric({k: ref[k] for k in keys}, {k: test[k] for k in keys}) for name, keys in groups.items()}


def compare(a, b, manifest, include_replay):
    states_a, states_b = a["states"], b["states"]
    assert len(states_a) == len(states_b) == STEPS + 1
    torch.testing.assert_close(states_a[0], states_b[0], atol=0, rtol=0)
    rows = []
    for i in range(STEPS):
        ref, test = a["steps"][i], b["steps"][i]
        ga, gb = a["grads"][i], b["grads"][i]
        row = compare_signals(ref, test, metric(ga, gb), manifest)
        row["step"] = i + 1
        row["grad_groups"] = group_metrics(ga, gb)
        da = subtract(states_a[i + 1], states_a[0])
        db = subtract(states_b[i + 1], states_b[0])
        row["delta"] = metric(da, db)
        row["delta_groups"] = group_metrics(da, db)
        row["step_delta"] = metric(subtract(states_a[i + 1], states_a[i]), subtract(states_b[i + 1], states_b[i]))
        if include_replay:
            replay = b["replay"][i]
            row["replay"] = compare_signals(ref, replay, replay["grad_metric"], manifest)
            for source in ("free", "replay"):
                forced = b["forced_" + source].get(i)
                observed = row if source == "free" else row["replay"]
                assert bool(observed["valid_flips"]) == (forced is not None)
                if forced is not None:
                    fixed = compare_signals(ref, forced, forced["grad_metric"], manifest)
                    assert not fixed["valid_flips"]
                    observed["fixed_routes"] = fixed
        rows.append(row)
    return rows


def summarize(rows):
    active = [r for r in rows if r["active_flips"]]
    no_change = [r for r in rows if not r["active_flips"]]
    fixed = [r["fixed_routes"] for r in active if "fixed_routes" in r]
    peaks = max(rows, key=lambda r: r["grad"]["rel"])
    result = dict(
        loss_abs_mean=mean(r["loss_abs"] for r in rows),
        loss_abs_max=max(r["loss_abs"] for r in rows),
        grad_rel_mean=mean(r["grad"]["rel"] for r in rows),
        grad_rel_max=peaks["grad"]["rel"],
        grad_max_step=peaks["step"],
        grad_min_cos=min(r["grad"]["cos"] for r in rows),
        valid_flips=sum(r["valid_flips"] for r in rows),
        active_flips=sum(r["active_flips"] for r in rows),
        active_flip_steps=[r["step"] for r in active],
        grad_rel_mean_without_active_flip=mean(r["grad"]["rel"] for r in no_change) if no_change else None,
        grad_rel_mean_with_active_flip=mean(r["grad"]["rel"] for r in active) if active else None,
        grad_rel_mean_with_fixed_routes_on_active_flip_steps=mean(r["grad"]["rel"] for r in fixed) if fixed else None,
    )
    if "delta" in rows[0]:
        result["final_delta_rel"] = rows[-1]["delta"]["rel"]
        result["final_delta_cos"] = rows[-1]["delta"]["cos"]
        result["delta_rel_max"] = max(r["delta"]["rel"] for r in rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("--out", type=Path, default=Path("multi-report.json"))
    args = p.parse_args()
    torch.set_num_threads(1)
    a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in (args.reference, args.test)]
    manifest = a["manifest"]
    assert manifest == b["manifest"] and manifest["steps"] == STEPS and manifest["version"] == VERSION
    assert len(set(manifest["samples"])) == STEPS
    replay = "teacher_hash" in b
    if replay:
        assert b["teacher_hash"] == hashlib.sha256(args.reference.read_bytes()).hexdigest(), "Wrong replay anchor"
    summary = {}
    report = dict(
        manifest=manifest,
        ref_device=a["device"],
        test_device=b["device"],
        ref_torch=a["torch"],
        test_torch=b["torch"],
        summary=summary,
        comparisons={},
    )
    csv_rows = []
    for suffix in ("fr", "tr"):
        eager, fa = "eager-" + suffix, "fa-" + suffix
        pairs = [
            ("ref_eager_vs_test_" + name, a["cases"][eager], b["cases"][name], replay)
            for name in (eager, fa)
            if name in b["cases"]
        ]
        if eager in b["cases"] and fa in b["cases"]:
            pairs.append(("test_eager_vs_test_" + fa, b["cases"][eager], b["cases"][fa], False))
        for name, first, second, with_replay in pairs:
            rows = compare(first, second, manifest, with_replay)
            report["comparisons"][name] = rows
            for mode in ["free", "replay"] if with_replay else ["free"]:
                signals = rows if mode == "free" else [dict(r["replay"], step=r["step"]) for r in rows]
                key = name + "/" + mode
                summary[key] = summarize(signals)
                print(key, json.dumps(summary[key], allow_nan=False))
                for r in signals:
                    fixed = r.get("fixed_routes", {})
                    csv_rows.append(
                        dict(
                            comparison=name,
                            mode=mode,
                            step=r["step"],
                            loss_ref=r["loss_ref"],
                            loss_test=r["loss_test"],
                            loss_abs=r["loss_abs"],
                            grad_rel=r["grad"]["rel"],
                            grad_cos=r["grad"]["cos"],
                            pred_rel=r["active_pred"]["rel"],
                            dx_rel=r["dx"]["rel"],
                            delta_rel=r.get("delta", {}).get("rel"),
                            step_delta_rel=r.get("step_delta", {}).get("rel"),
                            valid_flips=r["valid_flips"],
                            active_flips=r["active_flips"],
                            fixed_grad_rel=fixed.get("grad", {}).get("rel"),
                            fixed_loss_abs=fixed.get("loss_abs"),
                        )
                    )
    assert args.out.suffix == ".json" and csv_rows
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    with args.out.with_suffix(".csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
