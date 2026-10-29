"""Two removable centroid umbrellas; no sampling grid or dynamics allocation."""
import math
import numpy as np
import openmm as mm

NAMES = ('packing_k57', 'packing_c57', 'packing_k58', 'packing_c58')
RING = ('N1', 'C2', 'N3', 'C4', 'C5', 'C6')


def base_groups(topology):
    """Original residue-5/7/8 equal-weight six-ring centroids, zero-based atoms."""
    residues = list(topology.residues())
    if len(residues) < 12:
        raise ValueError('Expected at least the twelve RNA residues')
    groups = []
    for position in (5, 7, 8):
        residue = residues[position-1]
        atoms = list(residue.atoms())
        by_name = {a.name: a for a in atoms}
        if len(by_name) != len(atoms) or any(n not in by_name for n in RING):
            raise ValueError('Missing or duplicate ring atom at residue '+str(position))
        if any(by_name[n].element.symbol not in ('C', 'N') for n in RING):
            raise ValueError('Unexpected ring element')
        groups.append(tuple(by_name[n].index for n in RING))
    if len(set(sum(groups, ()))) != 18:
        raise ValueError('The three six-atom rings must be disjoint')
    return tuple(groups)


def parameters(values):
    if set(values) != set(NAMES):
        raise ValueError('All four packing parameters are required')
    out = {n: float(values[n]) for n in NAMES}
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError('Parameters must be finite')
    if out[NAMES[0]] < 0 or out[NAMES[2]] < 0 or out[NAMES[1]] <= 0 or out[NAMES[3]] <= 0:
        raise ValueError('Stiffness must be nonnegative and centers positive')
    return out


def make_force(groups, particle_count, values, force_group=31):
    values = parameters(values)
    if len(groups) != 3 or any(len(g) != 6 for g in groups):
        raise ValueError('Require three six-atom groups')
    indices = [i for g in groups for i in g]
    if len(set(indices)) != 18 or any(type(i) is not int or not 0 <= i < particle_count for i in indices):
        raise ValueError('Invalid or overlapping atom indices')
    if type(force_group) is not int or not 0 <= force_group <= 31:
        raise ValueError('Invalid force group')
    force = mm.CustomCentroidBondForce(3,
        '0.5*packing_k57*(distance(g1,g2)-packing_c57)^2'
        '+0.5*packing_k58*(distance(g1,g3)-packing_c58)^2')
    for n in NAMES:
        force.addGlobalParameter(n, values[n])
    for group in groups:
        force.addGroup(list(group), [1.0]*6)
    force.addBond([0, 1, 2], [])
    force.setUsesPeriodicBoundaryConditions(False)
    force.setForceGroup(force_group)
    return force


def distances(xyz_nm, groups):
    xyz = np.asarray(xyz_nm, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Need finite N by 3 coordinates')
    centers = np.asarray([xyz[list(g)].mean(axis=0) for g in groups])
    return float(np.linalg.norm(centers[0]-centers[1])), float(np.linalg.norm(centers[0]-centers[2]))


def energy_kJ_mol(d57_nm, d58_nm, values):
    p = parameters(values)
    if any(not math.isfinite(d) or d < 0 for d in (d57_nm, d58_nm)):
        raise ValueError('Distances must be finite and nonnegative')
    return 0.5*p[NAMES[0]]*(d57_nm-p[NAMES[1]])**2 + 0.5*p[NAMES[2]]*(d58_nm-p[NAMES[3]])**2


def actual_parameters(context):
    return {n: float(context.getParameter(n)) for n in NAMES}


def set_parameters(context, values):
    """Caller must pause integration throughout this complete label update."""
    values = parameters(values)
    previous = actual_parameters(context)  # Validate all names before mutation.
    try:
        for n in NAMES:
            context.setParameter(n, values[n])
    except BaseException:
        for n in NAMES:
            context.setParameter(n, previous[n])
        raise
    if actual_parameters(context) != values:
        raise RuntimeError('Packing label was not applied exactly')
