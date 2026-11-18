"""Count the pseudouridine-5 N1-H to C4 OP2 contact per replica.

Usage: python tools/contact_by_replica.py <raw_run_dir> <out.csv>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

DIST_NM = 0.35
ANGLE_DEG = 135.0
PREPARATION_PS = 200.0
EXCHANGE_PS = 2000.0
NWINDOW = 4


def atom_indices(topology):
    """Index of each (residue number, atom name) in the saved RNA coordinates."""
    index = {}
    for line in topology.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            index[(int(line[22:26]), line[12:16].strip())] = len(index)
            if len(index) == 382: # RNA precedes water and ions in this topology
                break
    return index


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    index = atom_indices(run / "topology.pdb")
    n1, h1, op2 = index[(5, "N1")], index[(5, "HN1")], index[(4, "OP2")]
    edges = PREPARATION_PS + np.linspace(0.0, EXCHANGE_PS, NWINDOW + 1)
    half = PREPARATION_PS + EXCHANGE_PS / 2

    rows = []
    for net in (1, 2):
        for folder in sorted((run / f"network_{net:02d}").glob("resident_*")):
            source = json.loads((folder / "config.json").read_text())["source_id"]
            t, label, dist, contact = [], [], [], []
            for chunk in sorted((folder / "chunks").glob("chunk_*.npz")):
                with np.load(chunk) as frame:
                    x = frame["solute_xyz_nm"].astype(np.float64)
                    t.append(frame["elapsed_time_ps"])
                    label.append(frame["label_id"])
                d = np.linalg.norm(x[:, n1] - x[:, op2], axis=1)
                v1, v2 = x[:, n1] - x[:, h1], x[:, op2] - x[:, h1]
                cosine = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
                angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
                dist.append(d)
                contact.append((d <= DIST_NM) & (angle >= ANGLE_DEG))
            t, label, dist, contact = map(np.concatenate, (t, label, dist, contact))
            exchange = t > PREPARATION_PS
            reference = exchange & (label == 1) # unscaled replica
            row = {
                "network": net,
                "replica": int(folder.name.split("_")[1]),
                "start_structure": source,
                "N1_OP2_nm_first_frame": f"{dist[np.argmin(t)]:.3f}",
                "contact_pct_preparation": f"{100 * contact[~exchange].mean():.1f}",
            }
            for k in range(NWINDOW):
                window = (t > edges[k]) & (t <= edges[k + 1])
                name = f"contact_pct_{(edges[k] - PREPARATION_PS) / 1000:.1f}_{(edges[k + 1] - PREPARATION_PS) / 1000:.1f}ns"
                row[name] = f"{100 * contact[window].mean():.1f}"
            row["contact_frames_all_lambda"] = int(contact[exchange].sum())
            row["frames_at_lambda1"] = int(reference.sum())
            row["contact_frames_at_lambda1_first_half"] = int((contact & reference & (t <= half)).sum())
            row["contact_frames_at_lambda1_second_half"] = int((contact & reference & (t > half)).sum())
            rows.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for net in (1, 2):
        mine = [r for r in rows if r["network"] == net]
        first = sum(r["contact_frames_at_lambda1_first_half"] for r in mine)
        second = sum(r["contact_frames_at_lambda1_second_half"] for r in mine)
        total = sum(r["frames_at_lambda1"] for r in mine)
        print(f"network {net}: contact in {first + second} of {total} frames at lambda = 1 "
              f"(first half {first}, second half {second})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
