"""Summarise exchange attempts, per-pair acceptance and run timing from REST2 event logs."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

LONG_GAP_SECONDS = 120.0 # longer gaps count as idle time


def exchange_tables(run_dir, out_dir):
    pair = defaultdict(lambda: [0, 0])
    with (out_dir / "exchange_attempts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "cycle", "event_index", "edge_index", "label_low", "label_high",
                         "accepted", "log_acceptance", "log_uniform"])
        for network in (1, 2):
            path = run_dir / f"network_{network:02d}" / "exchange_events.jsonl"
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    low, high = sorted(event["labels"])
                    accepted = int(bool(event["accepted"]))
                    writer.writerow([event["network_id"], event["cycle"], event["event_index"],
                                     event["edge_index"], low, high, accepted,
                                     repr(event["log_acceptance"]), repr(event["log_uniform"])])
                    pair[(network, low, high)][0] += 1
                    pair[(network, low, high)][1] += accepted
    with (out_dir / "exchange_acceptance_by_pair.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "label_low", "label_high", "attempts", "accepted", "acceptance_rate"])
        for (network, low, high), (attempts, accepted) in sorted(pair.items()):
            writer.writerow([network, low, high, attempts, accepted, f"{accepted / attempts:.4f}"])
    return pair


def timing(run_dir, out_dir, timestep_ps):
    per_network = defaultdict(lambda: dict(first=None, last=None, previous=None, active=0.0, idle=0.0,
                                           long_gaps=0, steps=defaultdict(int), phase_first={}, phase_last={}))
    with (run_dir / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            network = event.get("network_id")
            stamp = event.get("utc")
            if network is None or stamp is None:
                continue
            when = datetime.fromisoformat(stamp)
            record = per_network[network]
            record["first"] = record["first"] or when
            if record["previous"] is not None:
                gap = (when - record["previous"]).total_seconds()
                if gap > LONG_GAP_SECONDS:
                    record["idle"] += gap
                    record["long_gaps"] += 1
                else:
                    record["active"] += gap
            record["previous"] = record["last"] = when
            if event.get("event") == "INTEGRATION_RESERVED":
                phase = str(event.get("phase"))
                record["steps"][phase] += event["end_step"] - event["start_step"]
                record["phase_first"].setdefault(phase, when)
                record["phase_last"][phase] = when
    summary = {"timestep_ps": timestep_ps, "long_gap_threshold_seconds": LONG_GAP_SECONDS, "networks": {}}
    for network, record in sorted(per_network.items()):
        total_steps = sum(record["steps"].values())
        simulated_ns = total_steps * timestep_ps / 1000.0
        wall = (record["last"] - record["first"]).total_seconds()
        summary["networks"][str(network)] = {
            "first_event_utc": record["first"].isoformat(),
            "last_event_utc": record["last"].isoformat(),
            "wall_clock_hours": round(wall / 3600.0, 3),
            "active_hours_excluding_long_gaps": round(record["active"] / 3600.0, 3),
            "idle_hours_in_long_gaps": round(record["idle"] / 3600.0, 3),
            "long_gap_count": record["long_gaps"],
            "md_steps_all_replicas": total_steps,
            "simulated_ns_all_replicas": round(simulated_ns, 3),
            "aggregate_ns_per_day_wall_clock": round(simulated_ns / (wall / 86400.0), 2),
            "aggregate_ns_per_day_active": round(simulated_ns / (record["active"] / 86400.0), 2),
            "phases": {
                phase: {
                    "md_steps_all_replicas": steps,
                    "hours_first_to_last_interval": round(
                        (record["phase_last"][phase] - record["phase_first"][phase]).total_seconds() / 3600.0, 3),
                }
                for phase, steps in sorted(record["steps"].items())
            },
        }
    (out_dir / "timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--timestep-ps", type=float, default=0.001)
    options = parser.parse_args()
    options.out_dir.mkdir(parents=True, exist_ok=True)
    pair = exchange_tables(options.run_dir, options.out_dir)
    summary = timing(options.run_dir, options.out_dir, options.timestep_ps)
    for network in (1, 2):
        counts = [values for (net, _, _), values in pair.items() if net == network]
        rates = [accepted / attempts for attempts, accepted in counts]
        attempts = sum(total for total, _ in counts)
        accepted = sum(passed for _, passed in counts)
        print(f"network {network}: {attempts} attempts, {accepted} accepted ({accepted / attempts:.3f}); "
              f"per-pair rate min {min(rates):.3f} max {max(rates):.3f}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
