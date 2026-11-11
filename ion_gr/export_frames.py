"""Export exchange-phase frames and their category labels for gr0 and gr.

The little-endian RNAGR001 header holds four int32 values (nframe, n1, n2,
ncat). It precedes float32 boxes, int32 category IDs, and float32 coordinates
for each atom group. The JSON sidecar identifies the groups and categories.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MAGIC = b"RNAGR001"
PHOSPHATE_OXYGENS = ("OP1", "OP2", "O1P", "O2P")
STATIONARY = 2 # exchange phase

GROUP1 = {
    "OP": ("non-bridging phosphate oxygens", lambda name, resname: name in PHOSPHATE_OXYGENS),
    "P": ("phosphorus atoms", lambda name, resname: name == "P"),
    "RNA": ("all RNA atoms", lambda name, resname: True),
}
GROUP2 = {
    "NA": ("sodium ions", lambda name, resname: resname == "NA"),
    "CL": ("chloride ions", lambda name, resname: resname == "CL"),
    "IONS": ("all ions", lambda name, resname: True),
}
STATE_NAMES = [f"network {n}, {s}" for n in (1, 2) for s in ("loop A", "loop B", "neither")]

PREPARATION_PS = 200.0
EXCHANGE_PS = 2000.0
NWINDOW = 4
WINDOW_PS = EXCHANGE_PS / NWINDOW
WINDOW_NAMES = [f"network {n}, {int(w * WINDOW_PS)}-{int((w + 1) * WINDOW_PS)} ps"
                for n in (1, 2) for w in range(NWINDOW)]


def read_topology(path):
    """Return the RNA atoms and the ions of topology.pdb, each in file order."""
    rna, ions = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom = (line[12:16].strip(), line[17:20].strip(), int(line[22:26]))
        if atom[1] in ("NA", "CL"):
            ions.append(atom)
        elif atom[1] != "HOH":
            rna.append(atom)
    return rna, ions


def pick(atoms, test):
    return [index for index, (name, resname, _) in enumerate(atoms) if test(name, resname)]


def categories(scheme, network, chunk, observations_path):
    """Return the frame mask and zero-based category IDs."""
    keep = chunk["phase_code"] == STATIONARY
    label = chunk["label_id"]
    if scheme == "none":
        return keep, np.zeros(label.shape, np.int32)
    if scheme == "ladder":
        return keep, (label - 1).astype(np.int32)
    if scheme == "window":
        time_ps = chunk["elapsed_time_ps"] - PREPARATION_PS
        window = np.clip(np.ceil(time_ps / WINDOW_PS).astype(np.int32) - 1, 0, NWINDOW - 1)
        return keep & (label == 1), (NWINDOW * (network - 1) + window).astype(np.int32)
    keep = keep & (label == 1) # state counts use the unscaled frames
    cat = np.zeros(label.shape, np.int32)
    if keep.any():
        records = json.loads(observations_path.read_text(encoding="utf-8"))
        for k in np.nonzero(keep)[0]:
            record = records[k]
            if record["end_step"] != int(chunk["step"][k]):
                raise SystemExit(f"{observations_path}: record {k} does not match the frame step")
            if record["original_A"] and record["original_B"]:
                raise SystemExit(f"{observations_path}: frame {k} is in both loop regions")
            state = 0 if record["original_A"] else 1 if record["original_B"] else 2
            cat[k] = 3 * (network - 1) + state
    return keep, cat


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--group1", choices=sorted(GROUP1), default="OP")
    parser.add_argument("--group2", choices=sorted(GROUP2), default="NA")
    parser.add_argument("--category", choices=("ladder", "state", "window", "none"), default="ladder",
                        help="ladder: one category per ladder level; state: unscaled frames by network and "
                             "loop structure; window: unscaled frames by network and time window")
    parser.add_argument("--stride", type=int, default=1, help="keep every N-th frame of each replica")
    args = parser.parse_args()

    rna, ions = read_topology(args.run_dir / "topology.pdb")
    index1 = pick(rna, GROUP1[args.group1][1])
    index2 = pick(ions, GROUP2[args.group2][1])
    n1, n2 = len(index1), len(index2)

    chunk_paths = []
    for network in (1, 2):
        for resident in sorted((args.run_dir / f"network_{network:02d}").glob("resident_*")):
            chunk_paths += [(network, path) for path in sorted((resident / "chunks").glob("chunk_*.npz"))]
    capacity = 20 * len(chunk_paths)
    box = np.empty((capacity, 6), np.float32)
    cat = np.empty(capacity, np.int32)
    r1 = np.empty((capacity, n1, 3), np.float32)
    r2 = np.empty((capacity, n2, 3), np.float32)

    nframe, seen, last_resident, ladder = 0, 0, None, {}
    for network, path in chunk_paths:
        if path.parent != last_resident: # the stride restarts with each replica
            last_resident, seen = path.parent, 0
        with np.load(path) as chunk:
            observations = path.with_name(path.name.replace("chunk_", "observations_")).with_suffix(".json")
            keep, chunk_cat = categories(args.category, network, chunk, observations)
            if not keep.any():
                continue
            if len(rna) != chunk["solute_xyz_nm"].shape[1] or len(ions) != chunk["ion_xyz_nm"].shape[1]:
                raise SystemExit(f"{path}: atom counts do not match topology.pdb")
            for k in np.nonzero(keep)[0]:
                ladder[int(chunk["label_id"][k])] = float(chunk["lambda_value"][k])
                seen += 1
                if (seen - 1) % args.stride:
                    continue
                cell = chunk["box_nm"][k]
                if cell[0, 1] or cell[0, 2] or cell[1, 2]:
                    raise SystemExit(f"{path}: box vectors are not in lower-triangular form")
                box[nframe] = (cell[0, 0], cell[1, 0], cell[1, 1], cell[2, 0], cell[2, 1], cell[2, 2])
                cat[nframe] = chunk_cat[k]
                r1[nframe] = chunk["solute_xyz_nm"][k][index1]
                r2[nframe] = chunk["ion_xyz_nm"][k][index2]
                nframe += 1
    box, cat, r1, r2 = box[:nframe], cat[:nframe], r1[:nframe], r2[:nframe]

    if args.category == "ladder":
        names = [f"lambda {ladder[label]:.3f}" for label in sorted(ladder)]
    elif args.category == "state":
        names = STATE_NAMES
    elif args.category == "window":
        names = WINDOW_NAMES
    else:
        names = ["all frames"]
    ncat = len(names)
    if nframe == 0 or cat.min() < 0 or cat.max() >= ncat:
        raise SystemExit("no frames selected, or a frame category is out of range")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        handle.write(MAGIC)
        np.array([nframe, n1, n2, ncat], "<i4").tofile(handle)
        box.astype("<f4").tofile(handle)
        cat.astype("<i4").tofile(handle)
        r1.astype("<f4").tofile(handle)
        r2.astype("<f4").tofile(handle)

    heights = box[:, [0, 2, 5]].astype(np.float64) # ax, by, cz
    summary = {
        "file": args.out.name,
        "units": "nm",
        "nframe": nframe, "n1": n1, "n2": n2, "ncat": ncat,
        "group1": {"key": args.group1, "description": GROUP1[args.group1][0],
                   "atoms": [f"{rna[i][1]}{rna[i][2]}:{rna[i][0]}" for i in index1] if n1 <= 40 else f"{n1} atoms"},
        "group2": {"key": args.group2, "description": GROUP2[args.group2][0]},
        "category_scheme": args.category,
        "category_names": names,
        "frames_per_category": np.bincount(cat, minlength=ncat).tolist(),
        "stride": args.stride,
        "source": "network_01 and network_02, exchange phase only",
        "smallest_half_box_height_nm": round(float(heights.min()) / 2.0, 5),
        "mean_box_volume_nm3": round(float(heights.prod(axis=1).mean()), 4),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out.name}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
