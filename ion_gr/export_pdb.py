"""Export the middle loop-A and loop-B frames at lambda 1 for VMD.

The stem backbones align the two structures. Sodium ions within 0.30 nm
of a phosphate oxygen get a B-factor of 1.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONTACT_NM = 0.30
SHIFT_B_NM = 3.6
PHOSPHATE_OXYGENS = ("OP1", "OP2", "O1P", "O2P")
STEM = (1, 2, 3, 4, 9, 10, 11, 12)


def read_topology(path):
    """PDB lines of the RNA atoms and of the ions, each in file order."""
    rna, ions = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            resname = line[17:20].strip()
            if resname in ("NA", "CL"):
                ions.append(line)
            elif resname != "HOH":
                rna.append(line)
    return rna, ions


def middle_frame(run_dir, network, want):
    """Select the median frame by step among matches at lambda 1."""
    found = []
    for path in sorted((run_dir / f"network_{network:02d}").glob("resident_*/chunks/chunk_*.npz")):
        with np.load(path) as chunk:
            keep = (chunk["phase_code"] == 2) & (chunk["label_id"] == 1)
            if not keep.any():
                continue
            records = json.loads(path.with_name(path.name.replace("chunk_", "observations_"))
                                 .with_suffix(".json").read_text(encoding="utf-8"))
            for k in np.nonzero(keep)[0]:
                if records[k][want]:
                    found.append((int(chunk["step"][k]), path, int(k)))
    found.sort(key=lambda item: item[0])
    _, path, k = found[len(found) // 2]
    with np.load(path) as chunk:
        return (chunk["solute_xyz_nm"][k].copy(), chunk["ion_xyz_nm"][k].copy(), chunk["box_nm"][k].copy(),
                float(chunk["elapsed_time_ps"][k]), len(found))


def place_ions(rna, ions, box, oxygens):
    """Place each ion at its nearest phosphate oxygen image and flag contacts."""
    placed, contact = np.empty_like(ions), np.zeros(len(ions), bool)
    phosphate = rna[oxygens]
    for n, ion in enumerate(ions):
        d = phosphate - ion
        d -= np.rint(d[:, 2] / box[2, 2])[:, None] * box[2]
        d -= np.rint(d[:, 1] / box[1, 1])[:, None] * box[1]
        d -= np.rint(d[:, 0] / box[0, 0])[:, None] * box[0]
        dist = np.sqrt((d * d).sum(1))
        nearest = int(np.argmin(dist))
        placed[n] = phosphate[nearest] - d[nearest]
        contact[n] = dist[nearest] < CONTACT_NM
    return placed, contact


def superpose(mobile, target):
    """Fit mobile to target with the Kabsch rotation and translation."""
    cm, ct = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - cm).T @ (target - ct))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    return rotation, ct - cm @ rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    rna_lines, ion_lines = read_topology(args.run_dir / "topology.pdb")
    names = [line[12:16].strip() for line in rna_lines]
    resid = np.array([int(line[22:26]) for line in rna_lines])
    oxygens = [i for i, name in enumerate(names) if name in PHOSPHATE_OXYGENS]
    stem = [i for i, name in enumerate(names) if name in ("P", "C4'") and resid[i] in STEM]
    heavy = [i for i, name in enumerate(names) if not name.startswith("H")]
    sodium = [i for i, line in enumerate(ion_lines) if line[17:20].strip() == "NA"]

    frames, remarks = {}, []
    for chain, network, want in (("A", 1, "original_A"), ("B", 2, "original_B")):
        rna, ions, box, time_ps, count = middle_frame(args.run_dir, network, want)
        ions, contact = place_ions(rna, ions[sodium], box, oxygens)
        frames[chain] = [rna, ions, contact]
        remarks.append(f"REMARK chain {chain}: network {network}, loop {chain}, {time_ps:.1f} ps after the start of the run "
                       f"(middle of {count} such frames), {int(contact.sum())} Na+ in contact")

    rotation, shift = superpose(frames["B"][0][stem], frames["A"][0][stem])
    frames["B"][0] = frames["B"][0] @ rotation + shift
    frames["B"][1] = frames["B"][1] @ rotation + shift
    centre = frames["A"][0][heavy].mean(0)
    _, _, axes = np.linalg.svd(frames["A"][0][heavy] - centre)
    turn = np.array([axes[1], axes[0], np.cross(axes[1], axes[0])]).T # put the longest axis along y
    for chain, offset in (("A", 0.0), ("B", SHIFT_B_NM)):
        for part in (0, 1):
            frames[chain][part] = (frames[chain][part] - centre) @ turn + np.array([offset, 0.0, 0.0])

    lines, serial = remarks[:], 0
    for chain in ("A", "B"):
        rna, ions, contact = frames[chain]
        coords = np.vstack([rna, ions]) * 10.0 # nm -> Angstrom
        beta = np.concatenate([np.zeros(len(rna)), contact.astype(float)])
        source = rna_lines + [ion_lines[i] for i in sodium]
        for line, (x, y, z), b in zip(source, coords, beta):
            serial += 1
            line = line.ljust(80)
            lines.append(f"{line[:6]}{serial:5d}{line[11:21]}{chain}{line[22:30]}"
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{b:6.2f}{line[66:]}".rstrip())
        lines.append("TER")
    lines.append("END")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(remarks))
    print(f"wrote {args.out.name}: {serial} atoms")


if __name__ == "__main__":
    main()
