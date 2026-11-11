"""Check pair counts against NumPy and sample 125 periodic images per pair."""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

NHBIN = 140
RMAX = np.float32(1.4)
DRH = RMAX / np.float32(NHBIN)


def read_frames(path):
    with path.open("rb") as handle:
        if handle.read(8) != b"RNAGR001":
            raise SystemExit(f"{path}: not a frames file")
        nf, n1, n2, ncat = np.fromfile(handle, "<i4", 4)
        box = np.fromfile(handle, "<f4", 6 * nf).reshape(nf, 6)
        cat = np.fromfile(handle, "<i4", nf)
        r1 = np.fromfile(handle, "<f4", 3 * nf * n1).reshape(nf, n1, 3)
        r2 = np.fromfile(handle, "<f4", 3 * nf * n2).reshape(nf, n2, 3)
    return box, cat, r1, r2, int(ncat)


def reduce_to_cell(d, box):
    """Reduce displacements in place along c, then b, then a."""
    ax, bx, by, cx, cy, cz = (box[:, k][:, None, None] for k in range(6))
    s = np.rint(d[..., 2] / cz)
    d[..., 0] -= s * cx
    d[..., 1] -= s * cy
    d[..., 2] -= s * cz
    s = np.rint(d[..., 1] / by)
    d[..., 0] -= s * bx
    d[..., 1] -= s * by
    s = np.rint(d[..., 0] / ax)
    d[..., 0] -= s * ax
    return d


def reference_histogram(box, cat, r1, r2, ncat, batch=512):
    counts = np.zeros(ncat * NHBIN, np.int64)
    for start in range(0, len(cat), batch):
        stop = min(start + batch, len(cat))
        d = reduce_to_cell(r1[start:stop, :, None, :] - r2[start:stop, None, :, :], box[start:stop])
        r = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])
        ih = (r / DRH).astype(np.int64)
        index = cat[start:stop, None, None] * NHBIN + ih
        counts += np.bincount(index[ih < NHBIN], minlength=ncat * NHBIN)
    return counts.reshape(ncat, NHBIN)


def minimum_image_check(box, r1, r2, sample=200):
    """Count pairs for which the shortcut and a brute-force image search disagree below RMAX."""
    frames = np.unique(np.linspace(0, len(box) - 1, min(sample, len(box))).astype(int))
    b = box[frames].astype(np.float64)
    d = reduce_to_cell(r1[frames, :, None, :].astype(np.float64) - r2[frames, None, :, :], b)
    shortcut = np.sqrt((d * d).sum(-1))
    vectors = np.zeros((len(frames), 3, 3))
    vectors[:, 0, 0] = b[:, 0]
    vectors[:, 1, 0], vectors[:, 1, 1] = b[:, 1], b[:, 2]
    vectors[:, 2, 0], vectors[:, 2, 1], vectors[:, 2, 2] = b[:, 3], b[:, 4], b[:, 5]
    best = np.full(shortcut.shape, np.inf)
    for shift in itertools.product(range(-2, 3), repeat=3):
        offset = np.einsum("k,fkx->fx", np.array(shift, float), vectors)[:, None, None, :]
        best = np.minimum(best, np.sqrt(((d + offset) ** 2).sum(-1)))
    inside = best < float(RMAX)
    wrong = int((np.abs(shortcut - best)[inside] > 1e-9).sum())
    return len(frames), int(inside.sum()), wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames", type=Path)
    parser.add_argument("hist", type=Path)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="only check the minimum-image shortcut when the file has more frames than this")
    args = parser.parse_args()
    box, cat, r1, r2, ncat = read_frames(args.frames)

    nsample, ninside, nwrong = minimum_image_check(box, r1, r2)
    print(f"minimum image: {nsample} frames sampled, {ninside} pairs within RMAX, {nwrong} disagreements")
    ok = nwrong == 0

    if args.max_frames and len(cat) > args.max_frames:
        print(f"{len(cat)} frames: numpy recount skipped (--max-frames {args.max_frames})")
    else:
        reference = reference_histogram(box, cat, r1, r2, ncat)
        table = np.loadtxt(args.hist, ndmin=2)
        if table.shape != (NHBIN, ncat + 1):
            raise SystemExit(f"{args.hist}: expected {NHBIN} rows and {ncat + 1} columns, found {table.shape}")
        counts = table[:, 1:].T.astype(np.int64)
        different = counts != reference
        moved = int(np.abs(counts - reference).sum())
        print(f"pair counts: {int(reference.sum())} in the reference, {int(counts.sum())} in {args.hist.name}")
        print(f"bins that differ: {int(different.sum())} of {different.size}; counts moved: {moved}")
        ok = ok and moved <= 1e-5 * reference.sum() # allow for GPU rounding at bin edges
        print("IDENTICAL" if moved == 0 else "AGREES within 1e-5" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
