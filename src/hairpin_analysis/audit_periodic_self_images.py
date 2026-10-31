"""Whole-RNA/periodic-copy heavy-atom distances. Read-only; no Context."""
from pathlib import Path
from itertools import product
import argparse,hashlib,json,os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import openmm as mm
from openmm import app,unit
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
sys.path.insert(0,str(HERE))
from analyze_B0_feasibility import committed_frames
def no_context(*args,**kwargs):raise RuntimeError('Audit must not create Context')
mm.Context=no_context
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atom_id(a):return dict(index0=a.index,residue_position1=a.residue.index+1,residue_name=a.residue.name,atom_name=a.name,element=a.element.symbol)

def closest_image(xyz,box):
    """Min ||x_j+nB-x_i||; outside cube lower bound sigma_min*(R+1)-D."""
    x=np.asarray(xyz,dtype=float);box=np.asarray(box,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or box.shape!=(3,3):raise ValueError('Invalid arrays')
    if not np.isfinite(x).all() or not np.isfinite(box).all() or np.linalg.det(box)<=0:raise ValueError('Invalid coordinates/box')
    diff=x[None,:,:]-x[:,None,:];sq=np.einsum('ijk,ijk->ij',diff,diff)
    diameter=float(np.sqrt(sq.max()));singular=np.linalg.svd(box,compute_uv=False)
    best=float('inf');hit=None;history=[];evaluated=0;pruned=0
    for radius in range(1,13):
        shifts=[n for n in product(range(-radius,radius+1),repeat=3) if max(map(abs,n))==radius]
        shifts.sort(key=lambda n:(np.linalg.norm(np.asarray(n)@box),n))
        for n in shifts:
            shift=np.asarray(n)@box
            if np.linalg.norm(shift)-diameter>best+1e-12:pruned+=1;continue
            d2=sq+2*np.einsum('ijk,k->ij',diff,shift)+np.dot(shift,shift)
            minimum=float(d2.min())
            if minimum < -1e-10:raise ValueError('Squared-distance cancellation')
            d=float(np.sqrt(max(0.,minimum)));evaluated+=1
            if d<best:
                i,j=np.unravel_index(np.argmin(d2),d2.shape)
                direct=float(np.linalg.norm(x[j]+shift-x[i]))
                if abs(d-direct)>1e-10:raise ValueError('Direct/dot discrepancy')
                best=direct;hit=(int(i),int(j),list(n),shift.tolist())
        outside=float(singular[-1])*(radius+1)-diameter
        history.append(dict(radius=radius,minimum_nm=best,outside_cube_lower_bound_nm=outside))
        if radius>=2 and outside>best+1e-10:break
    else:raise ValueError('Uncertified lattice search')
    return dict(minimum_nm=best,first_index=hit[0],replica_index=hit[1],replica_integer_shift=hit[2],
        replica_cartesian_shift_nm=hit[3],heavy_atom_diameter_nm=diameter,box_singular_values_nm=singular.tolist(),
        search_radius=radius,search_history=history,search_complete=True,outside_cube_lower_bound_nm=outside,
        evaluated_shifts=evaluated,shifts_pruned_by_valid_bound=pruned)

def snapshot(xyz,box,atoms,bonds,heavy,cutoff,phase,time_ps,precision):
    xyz=np.asarray(xyz,dtype=float);box=np.asarray(box,dtype=float)
    lengths=np.linalg.norm(xyz[bonds[:,0]]-xyz[bonds[:,1]],axis=1)
    if not np.isfinite(lengths).all() or lengths.max()>.28 or lengths.min()<.05:raise ValueError('RNA not whole/covalently reasonable')
    r=closest_image(xyz[heavy],box)
    r['first_atom']=atom_id(atoms[heavy[r.pop('first_index')]])
    r['replica_atom']=atom_id(atoms[heavy[r.pop('replica_index')]])
    eps=None
    if precision=='float32':
        a=np.asarray(xyz[heavy],dtype=np.float32)
        spacing=np.maximum(np.abs(np.nextafter(a,np.float32(np.inf))-a),np.abs(a-np.nextafter(a,np.float32(-np.inf))))
        eps=2*float(np.max(np.linalg.norm(spacing.astype(float)/2,axis=1)))
    r.update(phase=phase,time_ps=time_ps,coordinate_precision=precision,coordinate_rounding_pair_distance_bound_nm=eps,
        box_nm=box.tolist(),volume_nm3=float(np.linalg.det(box)),box_vector_lengths_nm=np.linalg.norm(box,axis=1).tolist(),
        cutoff_nm=cutoff,separation_minus_cutoff_nm=r['minimum_nm']-cutoff,below_real_space_cutoff=r['minimum_nm']<cutoff,
        near_cutoff_within_0_25_nm=r['minimum_nm']<=cutoff+.25,whole_RNA_max_covalent_bond_nm=float(lengths.max()))
    return r

def sources():
    rows=[]
    for pos in (5,6):
        for shape,suffix in [('A','corrected_impropers_r0'),('B0','BottaroB0_corrected_impropers_r0'),('B1','BottaroB1_corrected_impropers_r0'),('B2','BottaroB2_corrected_impropers_r0'),('B0_conditioned','BottaroB0_boundary_conditioned_r0')]:
            rows.append(dict(chemistry='1MP',position=pos,shape=shape,role='primary',folder=f'1MP_pos{pos}_{suffix}'))
        for shape,suffix in [('A','corrected_impropers_r0'),('B0','BottaroB0_initialization_control_r0')]:
            rows.append(dict(chemistry='PSU',position=pos,shape=shape,role='available_Psi_control',folder=f'PSU_pos{pos}_{suffix}'))
    return rows

def load_run(spec):
    folder=RESEARCH/'dynamics/results'/spec['folder']
    names=['preparation.json','status.json','solvated_topology.pdb','solvated_system.xml','initial_positions_nm.npy','final_state.xml']
    paths={n:folder/n for n in names};hashes={str(p):sha(p) for p in paths.values()}
    prep=json.loads(paths['preparation.json'].read_text());status=json.loads(paths['status.json'].read_text())
    if status['state']!='complete':raise ValueError('Incomplete source '+str(folder))
    if prep['system_sha256']!=hashes[str(paths['solvated_system.xml'])] or status['signature']['system_sha256']!=prep['system_sha256']:raise ValueError('System signature differs')
    if sha(prep['forcefield'])!=prep['forcefield_sha256']:raise ValueError('Forcefield differs')
    hashes[str(Path(prep['forcefield']))]=prep['forcefield_sha256']
    pdb=app.PDBFile(str(paths['solvated_topology.pdb']));atoms=list(pdb.topology.atoms());ns=prep['solute_atoms']
    rna=[a for a in atoms if a.residue.index<12]
    if [a.index for a in rna]!=list(range(ns)):raise ValueError('RNA indexing changed')
    heavy=np.array([a.index for a in rna if a.element.symbol!='H'],dtype=int)
    bonds=np.array([(a.index,b.index) for a,b in pdb.topology.bonds() if a.index<ns and b.index<ns],dtype=int)
    system=mm.XmlSerializer.deserialize(paths['solvated_system.xml'].read_text())
    nb=[f for f in system.getForces() if isinstance(f,mm.NonbondedForce)]
    if len(nb)!=1:raise ValueError('Expected one native nonbonded force')
    nb=nb[0];cutoff=float(nb.getCutoffDistance().value_in_unit(unit.nanometer))
    initial=np.load(paths['initial_positions_nm.npy']);box=np.array([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()])
    if (folder/'initial_box_nm.npy').exists():
        hashes[str(folder/'initial_box_nm.npy')]=sha(folder/'initial_box_nm.npy')
        if not np.array_equal(box,np.load(folder/'initial_box_nm.npy')):raise ValueError('Initial box differs')
    state=mm.XmlSerializer.deserialize(paths['final_state.xml'].read_text())
    final=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    final_box=np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer));args=(atoms,bonds,heavy,cutoff)
    row=dict(spec,folder=str(folder),source_sha256=hashes,heavy_atom_count=len(heavy),solute_atom_count=ns,
        nonbonded_method=int(nb.getNonbondedMethod()),cutoff_nm=cutoff,switch_nm=float(nb.getSwitchingDistance().value_in_unit(unit.nanometer)),
        uses_LJ_switch=bool(nb.getUseSwitchingFunction()),initial=snapshot(initial,box,*args,'prepared_initial',0.,'float64'),
        final=snapshot(final,final_box,*args,'final',float(state.getTime().value_in_unit(unit.picosecond)),'float64'),sampled_frames=[])
    return row,args

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RESEARCH/'finite_size/periodic_self_image_audit.json')
    parser.add_argument('--initial-final-only',action='store_true')
    args=parser.parse_args();rows=[];topology_args=[]
    if args.out.exists():raise ValueError('Refuse overwrite')
    for spec in sources():
        row,a=load_run(spec);rows.append(row);topology_args.append(a)
        print(json.dumps(dict(folder=spec['folder'],initial_nm=row['initial']['minimum_nm'],final_nm=row['final']['minimum_nm'])),flush=True)
    near=any(r[k]['near_cutoff_within_0_25_nm'] for r in rows for k in ('initial','final'))
    if near and not args.initial_final_only:
        for row,a in zip(rows,topology_args):
            saved=committed_frames(row['folder'])
            if not saved['complete']:raise ValueError('Source ceased to be complete')
            for frame in saved['rows']:
                obs=frame['observation']
                s=snapshot(frame['xyz'],frame['box'],*a,obs['phase'],obs['time_ps'],'float32')
                s.update(step=frame['step'],source_file=str(frame['frame_path']),source_sha256=sha(frame['frame_path']),
                    observation_file=str(frame['observation_path']),observation_sha256=sha(frame['observation_path']),restraint_k=obs['restraint_k'])
                row['sampled_frames'].append(s)
            row['sampled_phase_summaries']={}
            for phase in ('equilibration','production'):
                selected=[s for s in row['sampled_frames'] if s['phase']==phase];values=np.array([s['minimum_nm'] for s in selected])
                row['sampled_phase_summaries'][phase]=dict(n=len(values),min_nm=float(values.min()),median_nm=float(np.median(values)),max_nm=float(values.max()),
                    count_below_cutoff=sum(s['below_real_space_cutoff'] for s in selected),count_near_cutoff=sum(s['near_cutoff_within_0_25_nm'] for s in selected),
                    worst_frame=min(selected,key=lambda s:s['minimum_nm'])['source_file'])
            print(json.dumps(dict(folder=Path(row['folder']).name,phase_summaries=row['sampled_phase_summaries'])),flush=True)
    for row in rows:
        for path,digest in row['source_sha256'].items():
            if sha(path)!=digest:raise ValueError('Source changed during audit')
    result=dict(status='COMPLETE',scope='Geometric self-image screening; no dynamics, force/box changes or free-energy inference.',
        code_sha256={str(Path(__file__)):sha(__file__)},runs=rows,sampled_scan_triggered=near and not args.initial_final_only,
        scan_rule='Scan all committed frames in all included runs if any initial/final separation <= actual cutoff+0.25 nm, unless initial-final-only flag is supplied.',
        definition='min over heavy atoms i,j and nonzero integer n of ||x_j+n B-x_i|| using whole RNA and saved row-vector box B. Zero shift excluded even for distinct atoms; i=j allowed for periodic copies.',
        completeness='Outside [-R,R]^3, distance >= sigma_min(B)*(R+1)-D with exact heavy-atom diameter D. Expand R until this exceeds observed minimum by 1e-10 nm; always cross-check at least R=2. Within-cube shifts can be pruned by ||nB||-D exceeding current minimum.',
        limitations=['Below-cutoff separation is a warning, not automatic simulation invalidity. This is geometry, not a decomposition of PME/exclusion energies.',
            'PME retains long-range periodic electrostatics even when heavy-atom separation exceeds cutoff. Passing does not remove finite-size effects or establish dilute-solution behavior.',
            'Sampling every 5 ps can miss closer transient approaches. These are correlated short preparation histories, not equilibrium distributions.',
            'Sampled solute coordinates are float32; each row bounds nearest-rounding pair-distance error. Initial/final coordinates and saved boxes use float64.',
            'Hydrogens are excluded by the requested definition. Hydrogen-mediated image interactions are not exhaustively screened.'])
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(str(args.out),flush=True)

if __name__=='__main__':main()
