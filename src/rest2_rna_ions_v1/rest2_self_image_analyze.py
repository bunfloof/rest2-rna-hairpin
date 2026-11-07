"""All-frame periodic-copy geometry supplement; complete primary analysis only."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,importlib.util,json,sys,time
import numpy as np

HERE=Path(__file__).resolve().parent;R=HERE.parent;PRIMARY=HERE
CERTIFIED=R/'hairpin_analysis/audit_periodic_self_images.py'
CERTIFIED_SHA='2481031944bcea4d3d3d9887e1d0b7841356fa95f057afa41a5a4f6e198a9821'
MODEL=R/'stationary_AB_sources_v1/prepared_v2/manifest.json'
MODEL_SHA='26192238f72effbdfe794b5e85a620e050346891b2e73d74739088a483f18fd9'
COUNTS=dict(networks=2,residents=28,all_frames=123200,preparation_frames=11200,stationary_frames=112000,exchange_attempts=52000)
STATUS='COMPLETE_ALL_FRAME_REST2_PERIODIC_SELF_IMAGE_GEOMETRY_SUPPLEMENT'
SCALARS=('minimum_nm','heavy_atom_diameter_nm','outside_cube_lower_bound_nm','certificate_margin_nm','volume_nm3','whole_RNA_max_covalent_bond_nm','separation_minus_cutoff_nm')
WINDOWS={'all_frames':(0,4400),'preparation_all':(0,400),'preparation_reference_lambda':(0,40),'preparation_ramp':(40,200),'preparation_fixed_assigned_lambda':(200,400),
 'stationary_all':(400,4400),'stationary_first_half':(400,2400),'stationary_second_half':(2400,4400)}
WINDOWS.update({f'stationary_block_{i+1:02d}':(400+500*i,900+500*i)for i in range(8)})

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);out=importlib.util.module_from_spec(spec);sys.modules[name]=out;spec.loader.exec_module(out);return out

require(sha(CERTIFIED)==CERTIFIED_SHA,'Certified primitive changed')
sys.path.insert(0,str(PRIMARY));primary=module('frozen_primary_stationary_analysis_for_self_image',PRIMARY/'analyze.py')
# The older certified module imports a helper whose historical absolute import
# is also named "geometry". Bind that import to its own unchanged hairpin module,
# then restore the primary analyzer's geometry module; neither source is edited.
primary_geometry_module=sys.modules.get('geometry')
sys.modules['geometry']=sys.modules.get('hairpin_analysis.geometry') or module('certified_hairpin_geometry',R/'hairpin_analysis/geometry.py')
try:certified=module('certified_periodic_self_image_geometry',CERTIFIED)
finally:
    if primary_geometry_module is not None:sys.modules['geometry']=primary_geometry_module
    else:sys.modules.pop('geometry',None)
# The certified module disables Context construction process-wide. Neither the
# primary capture checker nor this supplement creates a Context or evaluates energy.

def topology():
    require(sha(MODEL)==MODEL_SHA,'Source/model manifest changed');manifest=read(MODEL)
    p=MODEL.parent/'topology.pdb';require(sha(p)==manifest['artifact_sha256'][str(p)],'Topology changed')
    pdb=certified.app.PDBFile(str(p));atoms=list(pdb.topology.atoms());rna=[a for a in atoms if a.residue.index<12]
    require([a.index for a in rna]==list(range(382)),'RNA index mapping changed')
    heavy=np.array([a.index for a in rna if a.element.symbol!='H'],np.int32)
    bonds=np.array([(a.index,b.index)for a,b in pdb.topology.bonds()if a.index<382 and b.index<382],np.int32)
    system_path=MODEL.parent/'models/chiND_transfer/system.xml'
    require(sha(system_path)==manifest['models']['chiND_transfer']['system_sha256'],'Target System changed')
    system=certified.mm.XmlSerializer.deserialize(system_path.read_text())
    nb=[f for f in system.getForces()if isinstance(f,certified.mm.NonbondedForce)];require(len(nb)==1,'Nonbonded force ambiguous')
    cutoff=float(nb[0].getCutoffDistance().value_in_unit(certified.unit.nanometer));require(cutoff==1.,'Declared real-space cutoff changed')
    return atoms,bonds,heavy,cutoff,manifest

def measure(xyz,box,args,phase,time_ps):
    atoms,bonds,heavy,cutoff=args
    require(xyz.dtype==box.dtype==np.float64 and xyz.shape==(382,3)and box.shape==(3,3),'Float64 RNA/box schema required')
    r=certified.snapshot(xyz,box,atoms,bonds,heavy,cutoff,phase,time_ps,'float64')
    validate_certificate(r,xyz,box,heavy)
    return r

def validate_certificate(r,xyz,box,heavy):
    require(r['search_complete'] is True and r['coordinate_precision']=='float64'and r['coordinate_rounding_pair_distance_bound_nm'] is None,'Incomplete/incorrect precision certificate')
    radius=r['search_radius'];shift=r['replica_integer_shift'];history=r['search_history']
    require(type(radius)is int and 2<=radius<=12 and len(history)==radius,'Invalid search radius/history')
    require(len(shift)==3 and all(type(v)is int for v in shift)and any(shift)and max(map(abs,shift))<=radius,'Invalid nonzero-copy lattice shift')
    i=r['first_atom']['index0'];j=r['replica_atom']['index0'];require(i in heavy and j in heavy,'Pair is not RNA heavy atoms')
    cart=np.asarray(shift)@box;direct=float(np.linalg.norm(xyz[j]+cart-xyz[i]));minimum=r['minimum_nm']
    require(np.isfinite(minimum)and minimum>=0 and abs(minimum-direct)<=1e-10,'Direct pair reconstruction differs')
    require(np.allclose(cart,r['replica_cartesian_shift_nm'],rtol=0,atol=1e-12),'Cartesian lattice shift differs')
    sigma=np.asarray(r['box_singular_values_nm']);require(sigma.shape==(3,)and np.isfinite(sigma).all()and sigma[-1]>0,'Invalid singular-value certificate')
    require(np.allclose(sigma,np.linalg.svd(box,compute_uv=False),rtol=0,atol=1e-12),'Box singular values differ')
    diameter=r['heavy_atom_diameter_nm'];require(np.isfinite(diameter)and diameter>=0,'Invalid heavy diameter')
    bound=sigma[-1]*(radius+1)-diameter
    require(abs(bound-r['outside_cube_lower_bound_nm'])<=1e-12 and bound>minimum+1e-10,'Outside-cube certificate fails')
    previous=float('inf')
    for shell,h in enumerate(history,1):
        require(h['radius']==shell and np.isfinite(h['minimum_nm'])and h['minimum_nm']<=previous+1e-10,'Shell history differs')
        require(abs(h['outside_cube_lower_bound_nm']-(sigma[-1]*(shell+1)-diameter))<=1e-12,'Shell bound differs')
        previous=h['minimum_nm']
    require(abs(previous-minimum)<=1e-12,'Final shell minimum differs')
    require(r['evaluated_shifts']>0 and r['shifts_pruned_by_valid_bound']>=0 and r['evaluated_shifts']+r['shifts_pruned_by_valid_bound']==(2*radius+1)**3-1,'Shift enumeration accounting differs')
    require(r['below_real_space_cutoff']==(minimum<1.)and r['near_cutoff_within_0_25_nm']==(minimum<=1.25),'Fixed threshold mapping differs')

def load_complete(path,digest):
    path=Path(path).resolve();require(sha(path)==digest,'Primary analysis digest differs');report=read(path)
    require(report['status']==primary.RESULT and report['counts']==COUNTS and not(path.parent/'analysis_failure.json').exists(),'Complete primary cohort required')
    frozen=read(PRIMARY/'analysis_frozen_manifest.json');pins={str(path):digest,str(PRIMARY/'analysis_frozen_manifest.json'):sha(PRIMARY/'analysis_frozen_manifest.json')}
    for p,h in report['analysis_code_sha256'].items():require(frozen['analysis_files_sha256'].get(p)==h and sha(p)==h,'Primary analysis identity differs');pins[p]=h
    require(report['analysis_code_sha256'].get(str(PRIMARY/'analyze.py'))==frozen['analysis_files_sha256'][str(PRIMARY/'analyze.py')],'Primary analyzer identity absent')
    for p,h in report['input_sha256'].items():require(sha(p)==h,'Primary molecular input changed');pins[p]=h
    for p,h in report['artifact_sha256'].items():require(sha(p)==h,'Primary output changed');pins[p]=h
    root,capture,summary,networks=primary.complete_report(Path(report['source_report']),report['source_report_sha256'],report['producer_sha256'])
    pins[str(Path(report['source_report']))]=report['source_report_sha256']
    labels=read(path.parent/'labels.json');frame_map=read(path.parent/'frame_map.json')
    expected={(n,r,c,c*20,20)for n in(1,2)for r in range(1,15)for c in range(220)}
    require(len(frame_map)==6160 and {(x['network_id'],x['resident_id'],x['chunk_index'],x['first_frame_index'],x['frames'])for x in frame_map}==expected,'Primary frame map incomplete')
    for entry in frame_map:
        expected_path=root/f"network_{entry['network_id']:02d}"/f"resident_{entry['resident_id']:02d}"/'chunks'/f"chunk_{entry['chunk_index']:04d}.npz"
        require(Path(entry['positions'])==expected_path,'Primary frame source differs')
    return path.parent,root,labels,frame_map,pins

def summary(mask,minimum,pair,shift,atoms,start,network):
    selected=np.argwhere(mask);n=len(selected)
    if not n:return dict(frames=0,status='NO_OBSERVED_FRAMES',below_1nm=0,at_or_below_1_25nm=0,minimum_frame=None)
    values=minimum[mask];index=selected[int(np.argmin(values))];resident,local=map(int,index);frame=start+local;i,j=map(int,pair[resident,local])
    return dict(frames=n,below_1nm=int(np.count_nonzero(values<1.)),at_or_below_1_25nm=int(np.count_nonzero(values<=1.25)),
      minimum_nm=float(values.min()),median_nm=float(np.median(values)),maximum_nm=float(values.max()),percentiles5_95_nm=np.percentile(values,[5,95]).tolist(),
      minimum_frame=dict(network_id=network,resident_id=resident+1,frame_index=frame,elapsed_time_ps=(frame+1)*.5,
        minimum_nm=float(values.min()),first_atom=certified.atom_id(atoms[i]),replica_atom=certified.atom_id(atoms[j]),replica_integer_shift=shift[resident,local].tolist()))

def summarize(network,scalars,pair,shift,flags,flag_names,atoms,label_id,lambda_value):
    idx={name:flag_names.index(name)for name in flag_names};result={}
    for name,(start,stop)in WINDOWS.items():
        m=scalars[:,start:stop,0];p=pair[:,start:stop];sh=shift[:,start:stop];f=flags[:,start:stop]
        a=f[:,:,idx['original_A']];b=f[:,:,idx['original_B']];core=f[:,:,idx['core_intact']]
        groups={'all':np.ones(m.shape,bool),'original_A':a,'original_B':b,'unassigned':~(a|b),'core_intact':core,'core_violating':~core,'core_intact_unassigned':core&~(a|b)}
        ll=label_id[:,start:stop];reference=lambda_value[:,start:stop]==1.
        result[name]=dict(slice_indices=[start,stop],elapsed_interval_ps=[start*.5,stop*.5],interval_convention='left open, right closed',
          groups={g:summary(mask,m,p,sh,atoms,start,network)for g,mask in groups.items()},
          by_label={str(label):{g:summary(mask&(ll==label),m,p,sh,atoms,start,network)for g,mask in groups.items()}for label in range(1,15)},
          reference_observations={g:summary(mask&reference,m,p,sh,atoms,start,network)for g,mask in groups.items()},
          by_resident={str(r+1):{g:summary(mask& (np.arange(14)[:,None]==r),m,p,sh,atoms,start,network)for g,mask in groups.items()}for r in range(14)})
    return result

def network(root,primary_dir,n,args,labels,frame_map,output):
    atoms,bonds,heavy,cutoff=args;flag_names=labels['flag_names']
    with np.load(primary_dir/f'network_{n:02d}_all_descriptors.npz',allow_pickle=False)as z:
        flags=z['flags'].copy();label_id=z['label_id'].copy();times=z['elapsed_time_ps'].copy();phase=z['phase_code'].copy();lambda_value=z['lambda_value'].copy()
    require(flags.dtype==np.bool_ and flags.shape==(14,4400,len(flag_names)) and label_id.shape==times.shape==phase.shape==(14,4400),'Primary descriptor schema differs')
    require(np.array_equal(times,np.tile(np.arange(1,4401)*.5,(14,1)))and np.array_equal(phase,np.tile(np.r_[np.ones(400,np.int8),np.full(4000,2,np.int8)],(14,1))),'Primary clock/phase differs')
    require(np.array_equal(np.sort(label_id,axis=0),np.tile(np.arange(1,15)[:,None],(1,4400))),'Primary label permutation differs')
    scalar=np.empty((14,4400,len(SCALARS)),np.float64);pair=np.empty((14,4400,2),np.int32);shift=np.empty((14,4400,3),np.int16)
    cart=np.empty((14,4400,3),np.float64);singular=np.empty((14,4400,3),np.float64);counts=np.empty((14,4400,3),np.int32);boxes=np.empty((14,4400,3,3),np.float64)
    histories=[];offsets=[0];processed=0;started=time.perf_counter()
    entries=sorted((x for x in frame_map if x['network_id']==n),key=lambda x:(x['resident_id'],x['chunk_index']))
    for entry in entries:
        r=entry['resident_id']-1;c=entry['chunk_index']
        with np.load(entry['positions'],allow_pickle=False)as z:
            require(z['solute_xyz_nm'].shape==(20,382,3)and z['box_nm'].shape==(20,3,3),'RNA chunk shape differs')
            for j in range(20):
                i=c*20+j;require(z['step'][j]==(i+1)*500 and z['elapsed_time_ps'][j]==times[r,i]and z['phase_code'][j]==phase[r,i]and z['label_id'][j]==label_id[r,i] and z['lambda_value'][j]==lambda_value[r,i],'Raw/primary frame alignment differs')
                record=measure(z['solute_xyz_nm'][j],z['box_nm'][j],args,'preparation'if i<400 else'stationary',times[r,i])
                record['certificate_margin_nm']=record['outside_cube_lower_bound_nm']-record['minimum_nm']
                scalar[r,i]=[record[name]for name in SCALARS];pair[r,i]=[record['first_atom']['index0'],record['replica_atom']['index0']]
                shift[r,i]=record['replica_integer_shift'];cart[r,i]=record['replica_cartesian_shift_nm'];singular[r,i]=record['box_singular_values_nm']
                boxes[r,i]=z['box_nm'][j]
                counts[r,i]=[record[name]for name in ('search_radius','evaluated_shifts','shifts_pruned_by_valid_bound')]
                histories.extend([[h['minimum_nm'],h['outside_cube_lower_bound_nm']]for h in record['search_history']]);offsets.append(len(histories));processed+=1
        if (c+1)%50==0 or c==219:print(json.dumps(dict(network=n,resident=r+1,frames_in_resident=(c+1)*20,network_frames=processed,elapsed_CPU_wall_seconds=round(time.perf_counter()-started,3))),flush=True)
    require(processed==61600 and len(offsets)==61601 and len(histories)==int(counts[:,:,0].sum()),'Incomplete all-frame search histories')
    require(np.isfinite(scalar).all()and np.isfinite(singular).all()and np.isfinite(cart).all(),'Nonfinite geometry output')
    np.savez_compressed(output/f'network_{n:02d}_self_image.npz',scalars=scalar,atom_pair_index0=pair,replica_integer_shift=shift,
      replica_cartesian_shift_nm=cart,box_singular_values_nm=singular,certificate_counts=counts,
      shell_history=np.asarray(histories,np.float64),shell_offsets=np.asarray(offsets,np.int64),
      primary_flags=flags,label_id=label_id,lambda_value=lambda_value,box_nm=boxes,elapsed_time_ps=times,phase_code=phase,
      below_1nm=scalar[:,:,0]<1.,at_or_below_1_25nm=scalar[:,:,0]<=1.25)
    result=dict(network_id=n,frames=61600,preparation_frames=5600,stationary_frames=56000,all_searches_certified=True,
      windows=summarize(n,scalar,pair,shift,flags,flag_names,atoms,label_id,lambda_value),maximum_search_radius=int(counts[:,:,0].max()),minimum_certificate_margin_nm=float(scalar[:,:,3].min()))
    write(output/f'network_{n:02d}_summaries.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);p.add_argument('--analysis-sha256',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    output=args.output.resolve();require(output.parent==HERE and not output.exists(),'Fresh supplemental output required')
    frozen=read(HERE/'analysis_frozen_manifest.json')
    for path,digest in frozen['analysis_files_sha256'].items():require(sha(path)==digest,'Supplement source changed')
    primary_dir,root,labels,frame_map,pins=load_complete(args.analysis,args.analysis_sha256)
    atoms,bonds,heavy,cutoff,_=topology();output.mkdir()
    try:
        results=[network(root,primary_dir,n,(atoms,bonds,heavy,cutoff),labels,frame_map,output)for n in(1,2)]
        write(output/'labels.json',dict(scalar_names=SCALARS,atom_names=[certified.atom_id(a)for a in atoms[:382]],heavy_indices0=heavy.tolist(),
          primary_flag_names=labels['flag_names'],certificate_counts=['search_radius','evaluated_shifts','shifts_pruned_by_valid_bound'],
          shell_history_columns=['minimum_nm','outside_cube_lower_bound_nm'],shell_indexing='Offsets flatten resident-major then frame-major; each frame has radius rows in shell order1..R.',
          threshold_definitions=dict(below_1nm='minimum_nm < 1.00',at_or_below_1_25nm='minimum_nm <= 1.25'),windows=WINDOWS,
          fixed_labels=labels['fixed_labels'],reference_definition='All saved actual lambda_value==1 observations; during stationary capture exactly label1. Preparation label_id remains its assigned endpoint while lambda ramps.',
          interpretation='Threshold annotations retain every frame; no automatic invalidity, PME-energy, unsaved-transient or finite-size-independence claim.'))
        write(output/'frame_map.json',frame_map)
        for path,digest in pins.items():require(sha(path)==digest,'Bound primary analysis changed during supplement')
        for path,digest in frozen['analysis_files_sha256'].items():require(sha(path)==digest,'Supplement dependency changed')
        artifacts={str(p):sha(p)for p in output.iterdir()if p.is_file()}
        result=dict(status=STATUS,created_utc=datetime.now(timezone.utc).isoformat(),primary_analysis=str(args.analysis.resolve()),primary_analysis_sha256=args.analysis_sha256,
          input_sha256=pins,supplement_frozen_manifest_sha256=sha(HERE/'analysis_frozen_manifest.json'),analysis_files_sha256=frozen['analysis_files_sha256'],counts=COUNTS,
          all_searches_certified=True,artifact_sha256=artifacts,
          scope='Supplement specified prospectively before molecular execution; all frames and unfiltered reference observations retained. Geometry only; no automatic invalidity, PME energy decomposition, finite-size independence or thermodynamic claim.')
        write(output/'analysis.json',result);print(json.dumps(dict(status=STATUS,path=str(output/'analysis.json'),sha256=sha(output/'analysis.json'))))
    except BaseException as error:write(output/'analysis_failure.json',dict(status='FAILED_INCOMPLETE_SELF_IMAGE_SUPPLEMENT',error=repr(error)));raise

if __name__=='__main__':main()
