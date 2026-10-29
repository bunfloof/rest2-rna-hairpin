"""Geometry diagnostics for a 12-nt GGACUUCGGUCC-like hairpin.

Coordinates are nanometers. These observables describe selected geometry; they do
not estimate native-state populations, equilibrium occupancy, or folding energy.
Residue positions refer to the selected 12-residue map, not topology serial IDs.
"""
from itertools import product
import math
import numpy as np

BASES = {'A':'A','C':'C','G':'G','U':'U','PSU':'PSU','1MP':'1MP'}
ALIASES = {'OP1':('OP1','O1P'),'OP2':('OP2','O2P')}
RING_PYR = ('N1','C2','N3','C4','C5','C6')
RING_PUR = ('N9','C8','N7','C5','C6','N1','C2','N3','C4')
OFFSETS = np.array(list(product((-1,0,1),repeat=3)),dtype=float)
STEM = ((1,12),(2,11),(3,10),(4,9))
STACKS = ((4,5),(5,6),(6,7),(7,8),(8,9),(5,7),(5,8))
# Donor and acceptor identities are explicit. These five contacts were inspected
# in 2KOC model1 (source residues6..9 correspond to target5..8). The marginal
# N2 contact is retained as a raw observable, not declared a hydrogen bond.
LOOP_CONTACTS = (
    ('U5_O2prime_G8_O6',5,"O2'",8,'O6'),
    ('G8_N1_U5_O2',8,'N1',5,'O2'),
    ('U6_O2prime_G8_N7',6,"O2'",8,'N7'),
    ('C7_N4_U6_OP2',7,'N4',6,'OP2'),
    ('G8_N2_U5_O2_marginal',8,'N2',5,'O2'),
)

def minimum_image(vector, box=None):
    """Nearest image for a reduced triclinic box, with row-wise box vectors."""
    v=np.asarray(vector,dtype=float)
    if box is None:return v
    b=np.asarray(box,dtype=float)
    if b.shape!=(3,3) or abs(np.linalg.det(b))<1e-12:raise ValueError('Invalid box')
    shape=v.shape;flat=v.reshape(-1,3)
    frac=flat@np.linalg.inv(b)
    base=frac-np.rint(frac)
    candidates=(base[:,None,:]+OFFSETS[None,:,:])@b
    best=np.argmin(np.sum(candidates*candidates,axis=-1),axis=1)
    return candidates[np.arange(len(flat)),best].reshape(shape)

def distance(a,b,box=None):return float(np.linalg.norm(minimum_image(np.asarray(a)-b,box)))

def angle_deg(a,b,c,box=None):
    """Angle ABC at B, degrees; a zero-length vector returns NaN."""
    u=minimum_image(np.asarray(a)-b,box);v=minimum_image(np.asarray(c)-b,box)
    den=np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/den,-1,1)))) if den>1e-15 else float('nan')

def dihedral_deg(a,b,c,d,box=None):
    b0=-minimum_image(np.asarray(b)-a,box)
    b1=minimum_image(np.asarray(c)-b,box)
    b2=minimum_image(np.asarray(d)-c,box)
    norm=np.linalg.norm(b1)
    if norm<1e-15:return float('nan')
    b1=b1/norm;v=b0-np.dot(b0,b1)*b1;w=b2-np.dot(b2,b1)*b1
    if np.linalg.norm(v)*np.linalg.norm(w)<1e-15:return float('nan')
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1,v),w),np.dot(v,w))))

def signed_volume(center,a,b,c,box=None):
    """Oriented triple product /6, nm^3, fixed named-neighbor order."""
    vectors=minimum_image(np.asarray([a,b,c])-center,box)
    return float(np.linalg.det(vectors)/6)

def finite_json(value):
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    return value

class HairpinGeometry:
    def __init__(self,topology,residue_indices=None,reference_positions=None):
        self.topology=topology;self.atoms=list(topology.atoms());allres=list(topology.residues())
        if residue_indices is None:
            chosen=[r for r in allres if r.name in BASES]
            if len(chosen)!=12:raise ValueError('Select exactly12 RNA residues explicitly for non-12nt input')
        else:chosen=[allres[i] for i in residue_indices]
        if len(chosen)!=12 or any(r.name not in BASES for r in chosen):raise ValueError('Unsupported12-residue selection')
        self.res=chosen;self.maps=[{a.name:a.index for a in r.atoms()} for r in chosen]
        self.neighbors={a.index:[] for a in self.atoms}
        for a,b in topology.bonds():self.neighbors[a.index].append(b.index);self.neighbors[b.index].append(a.index)
        self.rna_indices={a.index for r in chosen for a in r.atoms()}
        self.water_o=[a.index for a in self.atoms if a.residue.name in ('HOH','WAT','SOL','TIP3') and a.element is not None and a.element.symbol=='O']
        self.phosphate_o=[a.index for r in chosen for a in r.atoms() if a.name in ('OP1','OP2','O1P','O2P')]
        self.rna_heavy=[a.index for a in self.atoms if a.index in self.rna_indices and a.element is not None and a.element.symbol!='H']
        self.reference_chirality=None
        if reference_positions is not None:
            ref=self.xyz(reference_positions)
            self.reference_chirality=self.chirality(ref,None)

    @staticmethod
    def xyz(positions):
        if hasattr(positions,'value_in_unit'):
            from openmm import unit
            positions=positions.value_in_unit(unit.nanometer)
        xyz=np.asarray(positions,dtype=float)
        if xyz.ndim!=2 or xyz.shape[1]!=3:raise ValueError('ExpectedNx3 positions in nm')
        return xyz

    def atom(self,pos,name):
        amap=self.maps[pos-1]
        for alias in ALIASES.get(name,(name,)):
            if alias in amap:return amap[alias]
        raise KeyError(f'Missingatom {pos}:{name}')

    def hydrogens(self,donor):
        return [i for i in self.neighbors[donor] if self.atoms[i].element is not None and self.atoms[i].element.symbol=='H']

    def contact(self,xyz,donor_pos,donor_name,acceptor_pos,acceptor_name,box=None):
        d=self.atom(donor_pos,donor_name);a=self.atom(acceptor_pos,acceptor_name)
        return self.contact_indices(xyz,d,a,box)

    def contact_indices(self,xyz,d,a,box=None):
        hs=self.hydrogens(d)
        candidates=[(angle_deg(xyz[d],xyz[h],xyz[a],box),distance(xyz[h],xyz[a],box),h) for h in hs]
        valid=[v for v in candidates if np.isfinite(v[0])]
        best=max(valid,key=lambda v:v[0]) if valid else (float('nan'),float('nan'),None)
        return dict(DA_nm=distance(xyz[d],xyz[a],box),DHA_deg=best[0],HA_nm=best[1],
                    hydrogen_name=self.atoms[best[2]].name if best[2] is not None else None,
                    donor_hydrogen_count=len(hs))

    def stem_contacts(self,xyz,box):
        rows={}
        for i,j in STEM:
            bi,bj=self.res[i-1].name,self.res[j-1].name
            if {bi,bj}=={'G','C'}:
                g,c=(i,j) if bi=='G' else (j,i)
                specs=[(g,'N1',c,'N3'),(c,'N4',g,'O6'),(g,'N2',c,'O2')]
            elif (bi=='A' and bj in ('U','PSU','1MP')) or (bj=='A' and bi in ('U','PSU','1MP')):
                a,u=(i,j) if bi=='A' else (j,i)
                specs=[(u,'N3',a,'N1'),(a,'N6',u,'O4')]
            else:raise ValueError(f'Unsupportedstem pairing {i}:{bi}-{j}:{bj}')
            for dp,dn,ap,an in specs:rows[f'{dp}:{dn}->{ap}:{an}']=self.contact(xyz,dp,dn,ap,an,box)
        return rows

    def chi(self,xyz,pos,box):
        base=self.res[pos-1].name
        if base in ('A','G'):names=("O4'","C1'",'N9','C4')
        elif base in ('PSU','1MP'):names=("O4'","C1'",'C5','C4')
        else:names=("O4'","C1'",'N1','C2')
        return dict(deg=dihedral_deg(*[xyz[self.atom(pos,n)] for n in names],box=box),atoms=list(names))

    def pucker(self,xyz,pos,box):
        # Altona-Sundaralingam nu0..nu4: C4-O4-C1-C2 through cyclic permutation.
        ring=("C4'","O4'","C1'","C2'","C3'")
        pts=[xyz[self.atom(pos,n)] for n in ring]
        nu=np.array([dihedral_deg(*[pts[(j+k)%5] for k in range(4)],box=box) for j in range(5)])
        numerator=(nu[4]+nu[1])-(nu[3]+nu[0])
        denominator=2*nu[2]*(math.sin(math.pi/5)+math.sin(2*math.pi/5))
        phase=math.atan2(numerator,denominator)%(2*math.pi)
        basis=np.cos(phase+4*math.pi/5*(np.arange(5)-2))
        amplitude=float(np.dot(nu,basis)/np.dot(basis,basis))
        return dict(phase_deg=math.degrees(phase),amplitude_deg=amplitude,nu_deg=nu.tolist(),
                    fit_rms_deg=float(np.sqrt(np.mean((nu-amplitude*basis)**2))))

    def plane(self,xyz,pos,box):
        names=RING_PUR if self.res[pos-1].name in ('A','G') else RING_PYR
        pts=np.array([xyz[self.atom(pos,n)] for n in names])
        pts=pts[0]+minimum_image(pts-pts[0],box)
        center=pts.mean(axis=0);_,s,v=np.linalg.svd(pts-center,full_matrices=False)
        return center,v[-1],float(s[-1]/math.sqrt(len(pts)))

    def stacking(self,xyz,pair,box):
        c1,n1,r1=self.plane(xyz,pair[0],box);c2,n2,r2=self.plane(xyz,pair[1],box)
        v=minimum_image(c2-c1,box);d=float(np.linalg.norm(v));dot=float(abs(np.dot(n1,n2)))
        h1,h2=abs(float(np.dot(v,n1))),abs(float(np.dot(v,n2)))
        return dict(centroid_nm=d,normal_angle_deg=float(np.degrees(np.arccos(np.clip(dot,0,1)))),
                    plane_height_nm=(h1+h2)/2,offset_nm=math.sqrt(max(0,d*d-((h1+h2)/2)**2)),
                    planarity_rms_nm=[r1,r2])

    def chirality(self,xyz,box):
        out={}
        for pos,r in enumerate(self.res,1):
            gly='N9' if r.name in ('A','G') else 'C5' if r.name in ('PSU','1MP') else 'N1'
            specs={"C1'":("O4'","C2'",gly),"C2'":("C1'","C3'","O2'"),
                   "C3'":("C2'","C4'","O3'"),"C4'":("C3'","O4'","C5'")}
            for center,ns in specs.items():
                out[f'{pos}:{center}']=signed_volume(xyz[self.atom(pos,center)],*[xyz[self.atom(pos,n)] for n in ns],box=box)
        return out

    def modification_contacts(self,xyz,box,da_cutoff=.35,angle_cutoff=135.):
        out={}
        for pos,r in enumerate(self.res,1):
            if r.name not in ('PSU','1MP'):continue
            n1=self.atom(pos,'N1');hs=self.hydrogens(n1)
            row={'residue_name':r.name,'N1_is_hydrogen_donor':bool(hs),
                 'geometric_selection':{'DA_nm_max':da_cutoff,'DHA_deg_min':angle_cutoff}}
            if r.name=='1MP' and hs:raise ValueError('m1Psi N1 incorrectly bonded to hydrogen')
            for label,indices in [('water',self.water_o),('phosphate',self.phosphate_o)]:
                indices=[a for a in indices if a<len(xyz)]
                if not indices:
                    row[label]={'available':False,'nearest_N1_O_nm':None,'selected_geometry_count':None};continue
                ds=np.linalg.norm(minimum_image(xyz[indices]-xyz[n1],box),axis=1)
                candidates=[(int(a),float(d)) for a,d in zip(indices,ds) if d<=max(.6,da_cutoff)]
                details=[dict(acceptor_index=a,acceptor_name=self.atoms[a].name,
                              acceptor_residue_id=self.atoms[a].residue.id,
                              **self.contact_indices(xyz,n1,a,box)) for a,d in candidates] if hs else []
                selected=[c for c in details if c['DA_nm']<=da_cutoff and c['DHA_deg']>=angle_cutoff]
                nearest=details[int(np.argmin([c['DA_nm'] for c in details]))] if details else None
                row[label]={'available':True,'nearest_N1_O_nm':float(ds.min()),
                            'selected_geometry_count':len(selected) if hs else None,
                            'nearest_donor_contact':nearest,'selected_contacts':selected}
            if r.name=='1MP':
                carbon=self.atom(pos,'C10')
                for label,inds in [('water_O',self.water_o),('RNA_heavy',self.rna_heavy)]:
                    inds=[a for a in inds if a<len(xyz) and self.atoms[a].residue!=r]
                    ds=np.linalg.norm(minimum_image(xyz[inds]-xyz[carbon],box),axis=1) if inds else np.array([])
                    row[f'methyl_{label}_nearest_nm']=float(ds.min()) if len(ds) else None
                    row[f'methyl_{label}_within045nm']=int(np.count_nonzero(ds<=.45)) if len(ds) else None
            out[str(pos)]=row
        return out

    def analyze(self,positions,box=None):
        xyz=self.xyz(positions)
        if max(self.rna_indices)>=len(xyz):raise ValueError('Missingselected solute atoms')
        if hasattr(box,'value_in_unit'):
            from openmm import unit
            box=box.value_in_unit(unit.nanometer)
        chi={str(i):self.chi(xyz,i,box) for i in range(1,13)}
        chirality=self.chirality(xyz,box)
        flipped=[]
        if self.reference_chirality is not None:
            flipped=[k for k,v in chirality.items() if not np.isfinite(v) or v*self.reference_chirality[k]<=0]
        nearly_planar=[k for k,v in chirality.items() if not np.isfinite(v) or abs(v)<1e-5]
        g8chi=chi['8']['deg']%360
        result={'sequence_tokens':[r.name for r in self.res],
                'stem':self.stem_contacts(xyz,box),
                'loop':{name:self.contact(xyz,dp,dn,ap,an,box) for name,dp,dn,ap,an in LOOP_CONTACTS},
                'chi':chi,'G8_chi_in_0to120_deg':bool(0<=g8chi<=120),
                'pucker':{str(i):self.pucker(xyz,i,box) for i in range(1,13)},
                'stacking':{f'{i}-{j}':self.stacking(xyz,(i,j),box) for i,j in STACKS},
                'chirality_volume_nm3':chirality,'chirality_reference_available':self.reference_chirality is not None,
                'chirality_sign_changes':flipped,'chirality_nearly_planar':nearly_planar,
                'modifications':self.modification_contacts(xyz,box),
                'scope':'Selected geometry only; no native-population, equilibrium, or stability inference.'}
        return finite_json(result)

    @staticmethod
    def compact(result):
        row={'stem_DA_max_nm':max(c['DA_nm'] for c in result['stem'].values()),
             'stem_DHA_min_deg':min((c['DHA_deg'] for c in result['stem'].values() if c['DHA_deg'] is not None),default=None),
             'G8_chi_deg':result['chi']['8']['deg'],'G8_chi_in_0to120_deg':result['G8_chi_in_0to120_deg'],
             'chirality_reference_available':result['chirality_reference_available'],
             'chirality_sign_change_count':len(result['chirality_sign_changes']),
             'chirality_nearly_planar_count':len(result['chirality_nearly_planar'])}
        for key,c in result['loop'].items():row[key+'_DA_nm']=c['DA_nm'];row[key+'_DHA_deg']=c['DHA_deg']
        for p in ('5','6','7','8'):
            row[f'chi_{p}_deg']=result['chi'][p]['deg'];row[f'pucker_{p}_phase_deg']=result['pucker'][p]['phase_deg']
        for key,c in result['stacking'].items():
            for field in ('centroid_nm','normal_angle_deg','plane_height_nm'):row[f'stack_{key}_{field}']=c[field]
        for p,c in result['modifications'].items():
            row[f'mod_{p}_N1_donor']=c['N1_is_hydrogen_donor']
            for label in ('water','phosphate'):
                row[f'mod_{p}_{label}_N1_nearest_nm']=c[label]['nearest_N1_O_nm']
                row[f'mod_{p}_{label}_DA035_angle135_count']=c[label]['selected_geometry_count']
            for field in ('methyl_water_O_nearest_nm','methyl_water_O_within045nm','methyl_RNA_heavy_nearest_nm','methyl_RNA_heavy_within045nm'):
                if field in c:row[f'mod_{p}_{field}']=c[field]
        return finite_json(row)
