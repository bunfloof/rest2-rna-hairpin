"""Separate, unlaunched finite boundary forces for fixed conformational regions.

Distances use equal-weight common-atom centroids. Molecular coordinates must be
whole; default intramolecular distances are not minimum-imaged. No lambda globals
are created. This module never mutates a supplied System or launches dynamics.
"""
from dataclasses import dataclass,asdict
import hashlib
import json
import math
import numpy as np
import openmm as mm

SIX_RING=('N1','C2','N3','C4','C5','C6')
R_KJ=0.00831446261815324


@dataclass(frozen=True)
class DistanceBoundary:
    name: str
    first: tuple
    second: tuple
    lower_nm: float|None
    upper_nm: float|None
    stiffness_kj_mol_nm2: float

    def validate(self,nparticles,allowed_atoms):
        if not self.name or not self.first or not self.second:raise ValueError('Named nonempty groups are required')
        for group in (self.first,self.second):
            if len(set(group))!=len(group):raise ValueError('A centroid group repeats an atom')
            if any(not isinstance(i,(int,np.integer)) or i<0 or i>=nparticles for i in group):raise ValueError('Invalid atom index')
            if not set(group)<=set(allowed_atoms):raise ValueError('Boundary includes an atom outside the approved common-atom set')
        if set(self.first)&set(self.second):raise ValueError('Distance groups overlap')
        if not np.isfinite(self.stiffness_kj_mol_nm2) or self.stiffness_kj_mol_nm2<=0:raise ValueError('Stiffness must be finite and positive')
        limits=[v for v in (self.lower_nm,self.upper_nm) if v is not None]
        if not limits or any(not np.isfinite(v) or v<0 for v in limits):raise ValueError('Require at least one finite nonnegative bound')
        if self.lower_nm is not None and self.upper_nm is not None and self.lower_nm>=self.upper_nm:
            raise ValueError('Finite bounds must define a region of positive width')


@dataclass(frozen=True)
class Region:
    name: str
    boundaries: tuple

    def validate(self,nparticles,allowed_atoms):
        if not self.name or not self.boundaries:raise ValueError('Named nonempty region required')
        if len({b.name for b in self.boundaries})!=len(self.boundaries):raise ValueError('Duplicate boundary labels')
        for b in self.boundaries:b.validate(nparticles,allowed_atoms)

    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def geometry_sha256(self):
        definition=asdict(self)
        for boundary in definition['boundaries']:boundary.pop('stiffness_kj_mol_nm2')
        return hashlib.sha256(json.dumps(definition,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def common_physical_atoms(topology_a,topology_b,map_a):
    """The HN1->C10 alias and all new methyl H are deliberately excluded."""
    aa=list(topology_a.atoms());bb=list(topology_b.atoms())
    return {j for i,j in map_a.items() if aa[i].name==bb[j].name and aa[i].element==bb[j].element}


def atom_group(topology,residue_position1based,names):
    residues=list(topology.residues())
    if not 1<=residue_position1based<=len(residues):raise ValueError('Residue position must be one-based and in range')
    r=residues[residue_position1based-1]
    named={a.name:a for a in r.atoms()}
    if any(name not in named for name in names):raise ValueError('Requested common atom is absent')
    return tuple(named[name].index for name in names)


def six_ring(topology,residue_position1based):
    # For G this excludes the fused N7/C8/N9 ring: it is not the all-purine center.
    return atom_group(topology,residue_position1based,SIX_RING)


def candidate_regions(topology,loop_stiffness=1000.,stem_stiffness=1000.,stem_max_nm=.40):
    """PROVISIONAL separated loop regions plus the same two-pair stem condition.

    This is an unlaunched definition sensitivity candidate, not a validated
    kinetic-state classifier. It must be frozen before modified-state outcomes.
    Positions refer to the target 12-mer GGAC(U/Psi/m1Psi)UCGGUCC numbering.
    """
    residues=list(topology.residues())
    if len(residues)<12 or any(residues[pos-1].name!=name for pos,name in [(3,'A'),(4,'C'),(7,'C'),(8,'G'),(9,'G'),(10,'U')]):
        raise ValueError('Target 12-mer core numbering/base identities do not match')
    r5,r7,r8=[six_ring(topology,p) for p in (5,7,8)]
    contacts=[(10,'N3',3,'N1'),(3,'N6',10,'O4'),(9,'N1',4,'N3'),(4,'N4',9,'O6'),(9,'N2',4,'O2')]
    stem=tuple(DistanceBoundary(f'stem_{p}{a}_{q}{b}',atom_group(topology,p,(a,)),atom_group(topology,q,(b,)),
                               None,stem_max_nm,stem_stiffness) for p,a,q,b in contacts)
    A=Region('A',(DistanceBoundary('d57',r5,r7,None,.60,loop_stiffness),
                  DistanceBoundary('d58',r5,r8,None,.72,loop_stiffness))+stem)
    B=Region('B',(DistanceBoundary('d57',r5,r7,.72,None,loop_stiffness),
                  DistanceBoundary('d58',r5,r8,.70,None,loop_stiffness))+stem)
    return A,B


def make_force(region,nparticles,allowed_atoms,periodic=False,force_group=30):
    region.validate(nparticles,allowed_atoms)
    expression=('0.5*k*(lower_active*max(0,lower-distance(g1,g2))^2+'
                'upper_active*max(0,distance(g1,g2)-upper)^2)')
    force=mm.CustomCentroidBondForce(2,expression)
    force.setName('Zero-inside region '+region.name+' '+region.sha256())
    for name in ('k','lower_active','lower','upper_active','upper'):force.addPerBondParameter(name)
    groups={}
    for b in region.boundaries:
        for atoms in (b.first,b.second):
            if atoms not in groups:
                groups[atoms]=force.addGroup(list(atoms),[1./len(atoms)]*len(atoms))
        force.addBond([groups[b.first],groups[b.second]],
            [b.stiffness_kj_mol_nm2,int(b.lower_nm is not None),b.lower_nm or 0.,
             int(b.upper_nm is not None),b.upper_nm or 0.])
    force.setUsesPeriodicBoundaryConditions(periodic);force.setForceGroup(force_group)
    assert force.getNumGlobalParameters()==0
    return force


def displacement(first,second,box_nm=None):
    delta=np.asarray(first)-np.asarray(second)
    if box_nm is not None:
        box=np.asarray(box_nm,float)
        if box.shape!=(3,3) or not np.allclose(box,np.diag(np.diag(box)),rtol=0,atol=1e-12) or np.any(np.diag(box)<=0):
            raise ValueError('Python periodic indicator currently supports orthorhombic boxes only')
        lengths=np.diag(box);delta-=lengths*np.rint(delta/lengths)
    return delta


def evaluate(region,xyz_nm,box_nm=None):
    """Independent analytic energy, force and exact region indicator.

    Supply box only when using a periodic boundary force. Ring atoms themselves
    must remain whole even in that mode; centroids do not unwrap individual atoms.
    """
    xyz=np.asarray(xyz_nm,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Invalid coordinates')
    forces=np.zeros_like(xyz);energy=0.;inside=True;values={};violations=[]
    for b in region.boundaries:
        a=xyz[list(b.first)].mean(axis=0);c=xyz[list(b.second)].mean(axis=0)
        delta=displacement(a,c,box_nm);r=float(np.linalg.norm(delta))
        if r<=1e-12:raise ValueError('Degenerate coincident centroids are unsupported')
        values[b.name]=r;derivative=0.
        if b.lower_nm is not None and r<b.lower_nm:
            inside=False;violations.append(b.name+':below');energy+=.5*b.stiffness_kj_mol_nm2*(r-b.lower_nm)**2
            derivative+=b.stiffness_kj_mol_nm2*(r-b.lower_nm)
        if b.upper_nm is not None and r>b.upper_nm:
            inside=False;violations.append(b.name+':above');energy+=.5*b.stiffness_kj_mol_nm2*(r-b.upper_nm)**2
            derivative+=b.stiffness_kj_mol_nm2*(r-b.upper_nm)
        force=-derivative*delta/r
        forces[list(b.first)]+=force/len(b.first);forces[list(b.second)]-=force/len(b.second)
    return dict(inside=inside,energy_kj_mol=float(energy),forces_kj_mol_nm=forces,values_nm=values,violations=violations)


def classify(regions,xyz_nm,box_nm=None):
    selected=[r.name for r in regions if evaluate(r,xyz_nm,box_nm)['inside']]
    return selected[0] if len(selected)==1 else 'UNASSIGNED' if not selected else 'OVERLAP'


def conditional_methylation(m_restrained_kj_mol,p_psi,p_methyl,temperature_k):
    if not (np.isfinite([m_restrained_kj_mol,p_psi,p_methyl,temperature_k]).all()
            and 0<p_psi<=1 and 0<p_methyl<=1 and temperature_k>0):
        raise ValueError('Require finite temperature and strictly positive measured region probabilities; zero observations are not an equilibrium zero')
    return float(m_restrained_kj_mol-R_KJ*temperature_k*math.log(p_methyl/p_psi))
