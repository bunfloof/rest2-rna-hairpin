"""Complete-cohort REST2 capture replay and descriptive analysis; no Context."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,math,sys
import numpy as np
import openmm as mm
from openmm import app,unit

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from stationary_AB_sources_v1 import manifest as source_manifest
from rest2_rna_ions_v1 import diagnostics,tempering
from stationary_AB_packing_analysis_v2 import geometry
from bias_label_exchange_math_v1 import exchange

MODEL=ROOT/'stationary_AB_sources_v1/prepared_v2/manifest.json'
SYSTEM=MODEL.parent/'models/chiND_transfer/system.xml';TOPOLOGY=MODEL.parent/'topology.pdb';PRODUCER=HERE/'run.py'
REFERENCE_METADATA=ROOT/'v7_d57_wall_ablation_device_v2/actual_diagnostic_v1/arm_01/context_metadata.json'
PASS='COMPLETE_FIXED_TWO_NETWORK_REST2_RNA_IONS_FEASIBILITY'
RESULT='COMPLETE_ALL_FRAME_REST2_RNA_IONS_ANALYSIS_NOT_EQUILIBRIUM'
COUNTS=dict(networks=2,residents=28,all_frames=123200,preparation_frames=11200,stationary_frames=112000,exchange_attempts=52000)
EDGES=[(i,i+1) for i in range(1,14,2)]+[(i,i+1) for i in range(2,14,2)]
EXTRA_SCALARS=('potential_kJ_mol','reference_U1_kJ_mol','kinetic_kJ_mol','core_direct_kJ_mol','core_analytic_kJ_mol',
 'temperature_K','volume_nm3','density_g_cm3','max_force_kJ_mol_nm','rms_force_kJ_mol_nm','max_constraint_error_nm',
 'max_constraint_relative_error','min_solute_bond_nm','max_solute_bond_nm','chirality_sign_change_count','chirality_nearly_planar_count')
SCALARS=geometry.GEOMETRY_NAMES+EXTRA_SCALARS+diagnostics.ION_NAMES+diagnostics.PLANARITY_NAMES
FLAGS=geometry.FLAG_NAMES

def forbidden(*args,**kwargs):raise RuntimeError('No Context or energy evaluation in complete-cohort analysis')
mm.Context=forbidden
def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def close(a,b,message,tol=1e-8):require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.allclose(a,b,rtol=0,atol=tol),message)
def energy_close(a,b,message):close(a,b,message,.001+1e-6*abs(float(b)))
def vector_sha(values):return hashlib.sha256(np.asarray(values,dtype='<f8').tobytes(order='C')).hexdigest()
def params(labels,label):return tempering.parameters(labels[label-1]['lambda'])
def pending_projection(event):
    """The durable pending file precedes both writes; the JSONL is the commit."""
    pending={key:value for key,value in event.items() if key not in ('permutation_after','pair_update_complete','actual_pair_parameters_after','full_pair_states_exactly_unchanged')}
    return pending|dict(stage='decision_before_pair_write',pair_writes_completed=[False,False])
def lambda_at_start(step,target):
    t=step*.001
    return 1. if t<20. else 1.+(target-1.)*(t-20.)/80. if t<100. else target
def expected_interval(n,r,index,permutations,labels):
    fixed=index>=400;completed=(index-400)//2 if fixed else 0;label=int(permutations[completed,r-1]) if fixed else r
    start=index*500;target=labels[label-1]['lambda'];lam=target if fixed else lambda_at_start(start,target)
    return dict(network_id=n,resident_id=r,start_step=start,end_step=start+500,elapsed_time_ps=(start+500)*.001,
        stationary_time_ps=(start+500-200000)*.001 if fixed else None,phase='stationary' if fixed else 'preparation',phase_code=2 if fixed else 1,
        label_id=label,lambda_value=lam,parameters=tempering.parameters(lam),completed_sweeps_before_interval=completed,
        parameter_application_time_ps=start*.001,label_semantics='Propagation label before any endpoint sweep; preparation lambda can differ from fixed label')

def complete_report(path,digest,producer_digest):
    path=Path(path).resolve();require(sha(path)==digest,'Campaign report digest differs');report=read(path);root=path.parent
    require(report['status']==PASS and report['frames']==123200 and report['exchange_attempts']==52000 and report['MD_steps']==61600000,'Both completed REST2 networks required')
    require(not(HERE/'CAMPAIGN_RUNNING.lock').exists() and not list(root.rglob('failure*.json')) and not list(root.rglob('partial_*')),'Running/failed/partial capture cannot be analyzed')
    require(sha(PRODUCER)==producer_digest==report['source_and_code_sha256'][str(PRODUCER)],'Producer identity differs')
    for p,h in report['source_and_code_sha256'].items():require(sha(p)==h,'Bound capture source changed: '+p)
    captured={str(p):sha(p) for p in root.iterdir() if p.is_file() and p!=path}
    require(captured==report['artifact_sha256'],'Campaign artifact closure differs')
    for name in ('power_inhibition.json','power_restore.json'):require(read(root/name)['success'],'Power record failed')
    summary=read(root/'prepared.json');release=read(root/'release.json');attempt=read(HERE/'ATTEMPT.json')
    require(summary['source_and_code_sha256']==report['source_and_code_sha256'],'Prepared source identity differs')
    require(release['status']=='ROOT_ALLOCATED_FIXED_REST2_RNA_IONS' and release['producer_sha256']==producer_digest and release['prepared_sha256']==sha(root/'prepared.json'),'Release producer/preparation differs')
    require(Path(attempt['output'])==root and attempt['release_sha256']==report['release_sha256']==sha(attempt['release']) and read(attempt['release'])==release,'Original release/attempt differs')
    for p,h in release['analysis_files_sha256'].items():require(sha(p)==h,'Bound analysis changed: '+p)
    for key in ('validation','static_validation','capacity_validation'):
        require(sha(release[key])==release[key+'_sha256'],'Bound check report changed: '+key)
    require(summary['capture']['rna_indices']==list(range(382)) and summary['capture']['ion_indices']==list(range(5521,5596)) and summary['capture']['fixed_energy_vector_label_order']==list(range(1,15)),'Saved atom/label order differs')
    expected_labels=[dict(id=i+1,effective_temperature_K=310.15*(600/310.15)**(i/13),**{'lambda':(310.15/600)**(i/13)}) for i in range(14)]
    require(summary['labels']==expected_labels and summary['edges']==[list(edge) for edge in EDGES],'Fixed ladder/edge graph differs')
    close(summary['beta_mol_kJ'],diagnostics.BETA,'Actual temperature/beta differs',1e-15)
    require([row['network_id'] for row in report['networks']]==[1,2],'Network order differs')
    networks=[]
    for n,item in enumerate(report['networks'],1):
        p=Path(item['path']);require(p==root/f'network_{n:02d}'/'report.json' and sha(p)==item['sha256'],'Network report identity differs');r=read(p)
        require(r['status']=='COMPLETE_NETWORK_REST2_RNA_IONS' and r['network_id']==n and r['residents']==14 and r['frames']==61600 and r['preparation_frames']==5600 and r['stationary_frames']==56000 and r['exchange_attempts']==26000 and r['sweeps']==2000 and r['MD_steps']==30800000,'Incomplete network')
        require({str(q):sha(q) for q in p.parent.rglob('*') if q.is_file() and q!=p}==r['artifact_sha256'],'Network artifact closure differs')
        require(read(p.parent/'context_disposal.json')==dict(constructed_contexts=14,context_wrappers_still_alive=0,network_complete_before_disposal=True),'Native Context disposal incomplete')
        networks.append(r)
    return root,report,summary,networks

def validate_identity(identity,step,box=None,arrays=None):
    require(set(identity)=={'state_sha256','time_ps','step'} and identity['step']==step,'Cache state/step schema differs')
    close(identity['time_ps'],step*.001,'Cache Context time differs',1e-6)
    hashes=identity['state_sha256'];require(set(hashes)=={'xyz_nm','velocities_nm_ps','box_nm'} and all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef') for h in hashes.values()),'Missing full-state cache hashes')
    if box is not None:require(hashes['box_nm']==hashlib.sha256(np.asarray(box,np.float64).tobytes(order='C')).hexdigest(),'Cache actual box differs')
    if arrays is not None:
        for key in hashes:require(hashes[key]==hashlib.sha256(arrays[key].tobytes(order='C')).hexdigest(),'Cache/full archive hash differs: '+key)

def exchanges(folder,n,summary,cycles=2000):
    require(type(cycles)is int and 1<=cycles<=2000,'Invalid fixture/production cycle count')
    labels=summary['labels'];edges=[tuple(x) for x in summary['edges']];require(edges==EDGES,'Exchange edges differ')
    rng=np.random.default_rng(20290000+1000*n+999)
    require(summary['exchange_rng_seeds'][str(n)]==20290000+1000*n+999 and rng.bit_generator.state==read(folder/'rng_initial.json'),'Initial exchange RNG differs')
    permutation=list(range(1,15));history=[permutation.copy()];sweeps=[];events=0;edge_counts={f'{i}_{j}':dict(attempts=0,accepted=0) for i,j in edges}
    with (folder/'exchange_events.jsonl').open() as stream:
        for cycle in range(1,cycles+1):
            sweep=read(folder/'sweeps'/f'sweep_{cycle:04d}.json');matrix=np.asarray(sweep['energy_matrix_resident_rows_label_columns'],np.float64)
            require(matrix.shape==(14,14) and np.isfinite(matrix).all() and vector_sha(matrix)==sweep['energy_matrix_sha256'],'Endpoint full-energy matrix differs')
            require(sweep['network_id']==n and sweep['cycle']==cycle and sweep['elapsed_time_ps']==200.+cycle and sweep['first_event_index']==(cycle-1)*13+1 and sweep['last_event_index']==cycle*13 and sweep['permutation_before']==permutation,'Sweep cursor/prior permutation differs')
            require(sweep['full_state_exactly_unchanged'] is True and sweep['no_propagation_during_sweep'] is True and len(sweep['pre_state_identities'])==14 and sweep['pre_state_identities']==sweep['post_state_identities'],'Paused sweep changed full states')
            for identity in sweep['pre_state_identities']:validate_identity(identity,200000+cycle*1000)
            for edge,(li,lj) in enumerate(edges,1):
                line=stream.readline();require(bool(line),'Missing exchange event');e=json.loads(line);events+=1
                require(e['network_id']==n and e['cycle']==cycle and e['edge_index']==edge and e['event_index']==events and e['elapsed_time_ps']==200.+cycle and e['stationary_time_ps']==cycle and e['stage']=='complete' and e['pair_update_complete'] is True and e['full_pair_states_exactly_unchanged'] is True,'Exchange cursor/completion differs')
                require(e['permutation_before']==permutation and e['labels']==[li,lj] and e['energy_matrix_sha256']==sweep['energy_matrix_sha256'],'Exchange mapping/cache matrix differs')
                ii=permutation.index(li);jj=permutation.index(lj);require(e['residents']==[ii+1,jj+1],'Current label holders differ')
                require(e['energy_argument_order']==['U_i_x_i','U_j_x_i','U_i_x_j','U_j_x_j'],'Four-energy argument order differs')
                energies=[float(matrix[ii,li-1]),float(matrix[ii,lj-1]),float(matrix[jj,li-1]),float(matrix[jj,lj-1])]
                require(e['total_energies_kJ_mol']==energies and e['cached_vector_sha256']==[vector_sha(matrix[k]) for k in (ii,jj)] and e['cached_state_identities']==[sweep['pre_state_identities'][k] for k in (ii,jj)],'Wrong direct cached row/column/configuration')
                require(e['actual_pair_parameters_before']==[params(labels,li),params(labels,lj)] and e['rng_before']==rng.bit_generator.state,'Pre-pair globals/RNG differ')
                raw=float(rng.random());uniform=1.-raw;logu=math.log(uniform);loga=exchange.log_acceptance(diagnostics.BETA,*energies)
                require(e['rng_after']==rng.bit_generator.state and e['uniform_raw_rng']==raw and e['uniform']==uniform,'PCG64 single-draw replay differs')
                close(e['beta_mol_kJ'],diagnostics.BETA,'Exchange beta differs',1e-15);close(e['log_uniform'],logu,'Log uniform differs',1e-14)
                if math.isfinite(loga):close(e['log_acceptance'],loga,'Acceptance exponent differs',1e-12)
                else:require(e['log_acceptance']=='-inf','Nonfinite acceptance encoding differs')
                accepted=logu<=loga;require(e['accepted'] is accepted and e['pair_writes_completed']==[accepted,accepted],'Acceptance/pair commit differs')
                if accepted:permutation[ii],permutation[jj]=permutation[jj],permutation[ii]
                require(e['permutation_after']==permutation and e['actual_pair_parameters_after']==[params(labels,permutation[ii]),params(labels,permutation[jj])],'Committed globals/permutation differ')
                count=edge_counts[f'{li}_{lj}'];count['attempts']+=1;count['accepted']+=int(accepted)
            require(sweep['permutation_after']==permutation,'Whole-sweep permutation differs');history.append(permutation.copy());sweeps.append(sweep)
        require(not stream.read().strip(),'Extra exchange events')
    require(events==cycles*13 and len(list((folder/'sweeps').glob('sweep_*.json')))==cycles,'Incomplete/extra sweep inventory')
    require(rng.bit_generator.state==read(folder/'rng_final.json') and permutation==read(folder/'final_permutation.json') and read(folder/'exchange_pending.json')==pending_projection(e),'Terminal RNG/permutation/prewrite pending cursor differs')
    return np.asarray(history,np.int16),sweeps,dict(attempts=events,accepted=sum(c['accepted'] for c in edge_counts.values()),edge_counts=edge_counts,independent_rng_stream_replayed=True,full_cached_total_energy_matrix_and_state_identity_replayed=True,interpretation='Label acceptance and visits are not structural transport or convergence.')

def state_arrays(z,forces=False):
    shapes={'xyz_nm':(5596,3),'velocities_nm_ps':(5596,3),'box_nm':(3,3)}
    if forces:shapes['forces_kJ_mol_nm']=(5596,3)
    for key,shape in shapes.items():require(z[key].dtype==np.float64 and z[key].shape==shape and np.isfinite(z[key]).all(),'Invalid full-state '+key)

def state_xml(path,z,row=None,expected_time=None,expected_parameters=None):
    state=mm.XmlSerializer.deserialize(Path(path).read_text())
    close(np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),z['xyz_nm'],'State XML coordinates differ',1e-12)
    close(np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond)),z['velocities_nm_ps'],'State XML velocities differ',1e-12)
    close(np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)),z['box_nm'],'State XML box differs',1e-12)
    if row is not None:
        close(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),row['potential_kJ_mol'],'State XML potential differs',1e-8)
        close(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole),row['kinetic_kJ_mol'],'State XML kinetic energy differs',1e-8)
        expected_parameters=row['actual_parameters']
    if expected_parameters is not None:require(all(dict(state.getParameters()).get(key)==value for key,value in expected_parameters.items()),'State XML REST2 globals differ')
    if expected_time is not None:close(state.getTime().value_in_unit(unit.picosecond),expected_time,'State XML clock differs',1e-6)

def validate_vector(row,box,labels,step,lambda_value):
    vector=row['direct_energy_vector'];values=np.asarray(vector['U_k_kJ_mol'],np.float64)
    require(values.shape==(14,) and np.isfinite(values).all(),'Missing/nonfinite full14 potential vector')
    require(vector['stage']=='complete' and vector['full_state_exactly_unchanged'] is True and vector['propagation_lambda']==lambda_value and vector['query_force_groups_unsigned']==0xffffffff,'Unfinished/wrong propagation-lambda/all-force probe')
    require(vector['actual_query_parameters']==[params(labels,i) for i in range(1,15)] and vector['restored_parameters']==tempering.parameters(lambda_value),'Fixed-label probes/restoration differ')
    require(vector['state_identity']==vector['final_state_identity'],'Full state changed during direct vector')
    validate_identity(vector['state_identity'],step,box=box)
    require(vector['energy_vector_sha256']==vector_sha(values),'Direct vector hash differs')
    require(row['reference_U1_kJ_mol']==float(values[0]),'Reference potential differs from direct U1')
    for i,label in enumerate(labels):
        if lambda_value==label['lambda']:energy_close(row['potential_kJ_mol'],values[i],'Actual current-lambda potential differs from its directly probed fixed label')
    return values

def observe(row,xyz,ions,box,geom,applied,heavy,na_mask):
    g=geom.measure(xyz,box);v=g['values'];flags=g['flags']
    require(row['actual_parameters']==applied and all(row['context_parameters'].get(k)==val for k,val in applied.items()),'Saved actual REST2 globals differ')
    require(row['context_parameters'].get(mm.MonteCarloBarostat.Pressure())==1. and row['context_parameters'].get(mm.MonteCarloBarostat.Temperature())==310.15,'Actual barostat T/P differs')
    for name in ('q_nm','d57_nm','d58_nm'):close(row['coordinates'][name],v[name],'Saved geometry differs: '+name)
    for name in ('original_A','original_B','core_intact'):require(row[name] is flags[name],'Saved region differs: '+name)
    for name in ('DA_nm','HA_nm','DHA_deg'):close(row['donor'][name],v[name],'Saved donor geometry differs')
    require(row['donor']['selected_DA035_angle135'] is flags['donor'],'Saved donor predicate differs')
    for name in geometry.CORE:close(row['core_distances_nm'][name],v[name],'Core contact differs')
    for name in ('centroid_nm','normal_angle_deg','plane_height_nm','offset_nm'):close(row['geometry']['C4_Psi5_packing'][name],v['C4_Psi5_'+name],'Saved stacking geometry differs')
    close(row['core_analytic_kJ_mol'],g['core_energy'],'Analytic core energy differs');energy_close(row['core_direct_kJ_mol'],g['core_energy'],'Direct common-core energy differs')
    close(row['temperature_K'],2*row['kinetic_kJ_mol']/((3*5596-5260-3)*diagnostics.R_KJ),'Actual thermostat temperature conversion differs')
    close(row['volume_nm3'],np.linalg.det(box),'Actual box volume differs')
    ion_values,certificate=diagnostics.ion_geometry(xyz,ions,box,heavy,na_mask)
    planes=base_planarity(xyz,geom.geom)
    close(planes[[3,4]],v['C4_Psi5_planarity_rms_nm'],'Independent all-base and stacking planarity differ',1e-12)
    planarity_values=dict(zip(diagnostics.PLANARITY_NAMES,np.r_[planes,planes.max()].tolist()))
    values=v|{name:row[name] for name in EXTRA_SCALARS if name in row}|ion_values|planarity_values|{
        'reference_U1_kJ_mol':row.get('reference_U1_kJ_mol',row['potential_kJ_mol']),
        'min_solute_bond_nm':row['geometry']['min_solute_bond_nm'],'max_solute_bond_nm':row['geometry']['max_solute_bond_nm'],
        'chirality_sign_change_count':len(row['geometry']['chirality_sign_changes']),'chirality_nearly_planar_count':len(row['geometry']['chirality_nearly_planar'])}
    vector=np.array([values[name] for name in SCALARS],np.float64)
    require(np.isfinite(vector).all() and np.isfinite(v['C4_Psi5_planarity_rms_nm']).all(),'Nonfinite descriptors')
    return g,vector,certificate

def base_planarity(xyz,hairpin):
    """All twelve rings on the already whole RNA; descriptive, no threshold."""
    values=np.array([hairpin.plane(xyz,res,None)[2] for res in range(1,13)],np.float64)
    require(values.shape==(12,) and np.isfinite(values).all(),'Invalid all-base planarity')
    return values

def structural_gate(row):
    g=row['geometry']
    require(not g['chirality_sign_changes'] and g['min_solute_bond_nm']>=.055 and g['max_solute_bond_nm']<=.28,'Saved gross covalent/stereochemistry gate failed')
    require(100.<row['temperature_K']<600. and .5<row['density_g_cm3']<1.6 and row['max_constraint_relative_error']<=1e-4,'Saved numerical gate failed')

def initialization(folder,spec,source,geom,heavy,na_mask):
    init=folder/'initialization';result=dict(source_id=spec['source_id'],stages={})
    with np.load(init/'raw_source.npz',allow_pickle=False) as raw:require(np.array_equal(raw['xyz_nm'],source['xyz_nm']) and np.array_equal(raw['box_nm'],source['box_nm']),'Raw packaged source differs')
    require(read(init/'actions.json')==dict(positions=1,box=1,position_constraints=1,velocity_generation=1,velocity_constraints=1),'Fresh preparation actions differ')
    source_g=geom.measure(source['xyz_nm'][:382],source['box_nm']);ion_values,cert=diagnostics.ion_geometry(source['xyz_nm'][:382],source['xyz_nm'][5521:5596],source['box_nm'],heavy,na_mask)
    result['raw_source']=dict(angles_deg=source_g['angles'].tolist(),values=source_g['values']|ion_values,flags=source_g['flags'],ion_certificate=cert.tolist())
    for stage in ('actual_raw','projected','minimized','fresh_velocities'):
        row=read(init/(stage+'.json'))
        require(row['phase']=='initialization' and row['initialization_stage']==stage and row['actual_step']==0 and row['context_time_ps']==0.,'Initialization advanced clock/stage differs')
        with np.load(init/(stage+'.npz'),allow_pickle=False) as z:
            state_arrays(z,True);state_xml(init/(stage+'.xml'),z,row,0.)
            g,v,cert=observe(row,z['xyz_nm'][:382],z['xyz_nm'][5521:5596],z['box_nm'],geom,tempering.parameters(1.),heavy,na_mask)
            close(row['source_displacement_max_abs_nm'],float(np.max(abs(z['xyz_nm']-source['xyz_nm']))),'Source displacement differs')
            if stage=='actual_raw':close(z['xyz_nm'],source['xyz_nm'],'Engine raw source differs',2e-6);close(z['box_nm'],source['box_nm'],'Engine source box differs',1e-12)
        if stage=='fresh_velocities':structural_gate(row)
        result['stages'][stage]=dict(angles_deg=g['angles'].tolist(),values=dict(zip(SCALARS,v.tolist())),flags=g['flags'],ion_certificate=cert.tolist(),source_displacement_max_abs_nm=row['source_displacement_max_abs_nm'])
    return result

def preparation(angles,scalars,flags,angle_labels):
    names=[row['name'] for row in angle_labels];out={}
    for name,(start,stop) in {'all':(0,400),'reference_lambda':(0,40),'lambda_ramp':(40,200),'fixed_assigned_lambda':(200,400)}.items():
        a=angles[:,start:stop];s=scalars[:,start:stop];f=flags[:,start:stop]
        out[name]=dict(elapsed_interval_ps=[start*.5,stop*.5],frames=int(a.shape[0]*a.shape[1]),
            geometry=diagnostics.compact_summary(a.reshape(-1,84),s.reshape(-1,len(SCALARS)),f.reshape(-1,len(FLAGS)),list(SCALARS),list(FLAGS),names),
            by_resident={str(r+1):diagnostics.compact_summary(a[r],s[r],f[r],list(SCALARS),list(FLAGS),names) for r in range(14)})
    return out

def network_capture(root,n,summary,network_report,geom,sources,heavy,na_mask,output):
    folder=root/f'network_{n:02d}';permutations,sweeps,exchange_summary=exchanges(folder,n,summary);labels=summary['labels']
    a=np.empty((14,4400,84),np.float64);s=np.empty((14,4400,len(SCALARS)),np.float64);f=np.empty((14,4400,len(FLAGS)),np.bool_)
    li=np.empty((14,4400),np.int16);lam=np.empty((14,4400),np.float64);ap=np.empty((14,4400,2),np.float64);energies=np.empty((14,4400,14),np.float64)
    ion_cert=np.empty((14,4400,5),np.float64);planarity=np.empty((14,4400,2),np.float64)
    times=np.tile(np.arange(1,4401,dtype=np.float64)[None,:]*.5,(14,1));initial=[];mapping=[];max_core_error=0.
    for r in range(1,15):
        rf=folder/f'resident_{r:02d}';spec=next(row for row in summary['residents'] if row['network_id']==n and row['resident_id']==r)
        require(read(rf/'config.json')==spec and sha(rf/'system.xml')==spec['system_sha256'],'Resident config/System differs')
        base_seed=20290000+1000*n+10*r
        require(spec['source_id']==('A' if n==1 else 'H_D' if r%2 else 'H_L') and spec['seeds']==dict(barostat=base_seed+1,integrator=base_seed+2,velocity=base_seed+3),'Resident source/seed differs')
        metadata=read(rf/'context_metadata.json');reference=read(REFERENCE_METADATA);ordinal={'DeviceIndex','OpenCLPlatformIndex'}
        require(metadata['platform']=='OpenCL' and metadata['openmm_version']==reference['openmm_version'] and set(metadata['properties'])==set(reference['properties']) and
            {k:v for k,v in metadata['properties'].items() if k not in ordinal}=={k:v for k,v in reference['properties'].items() if k not in ordinal},'Recorded actual device/precision differs')
        require(metadata['actual_pme_alpha_per_nm']==reference['actual_pme_alpha_per_nm'] and metadata['actual_pme_grid']==reference['actual_pme_grid'] and
            metadata['integration_groups_0_29_30_included'] is True and all(metadata['integration_force_groups_unsigned']&(1<<group) for group in (0,29,30)) and
            metadata['actual_integrator_seed']==base_seed+2 and metadata['recorded_before_initialization_and_warmup'] is True,'Recorded PME/integration groups/seed differs')
        require(read(rf/'status.json')==dict(state='complete',network_id=n,resident_id=r,steps=2200000,frames=4400,chunks=220,preparation_frames=400,stationary_frames=4000,final_label_id=int(permutations[-1,r-1])),'Resident terminal status differs')
        initial.append(initialization(rf,spec,sources[spec['source_id']],geom,heavy,na_mask))
        require(len(list((rf/'chunks').glob('chunk_*.npz')))==len(list((rf/'chunks').glob('observations_*.json')))==220,'Missing/extra frame chunks')
        full_steps=[]
        schema={'solute_xyz_nm':((20,382,3),np.float64),'ion_xyz_nm':((20,75,3),np.float64),'box_nm':((20,3,3),np.float64),
            'step':((20,),np.int64),'elapsed_time_ps':((20,),np.float64),'phase_code':((20,),np.int8),'label_id':((20,),np.int64),
            'lambda_value':((20,),np.float64),'actual_parameters':((20,2),np.float64),'U_k_kJ_mol':((20,14),np.float64),
            'actual_current_lambda_potential_kJ_mol':((20,),np.float64),'completed_sweeps_before_interval':((20,),np.int64)}
        for c in range(220):
            p=rf/'chunks'/f'chunk_{c:04d}.npz';jp=p.with_name(f'observations_{c:04d}.json');rows=read(jp);require(len(rows)==20,'Incomplete observation chunk')
            mapping.append(dict(network_id=n,resident_id=r,chunk_index=c,first_frame_index=c*20,frames=20,positions=str(p),observations=str(jp)))
            with np.load(p,allow_pickle=False) as z:
                require(set(z.files)==set(schema),'Unexpected/missing chunk fields')
                for key,(shape,dtype) in schema.items():require(z[key].shape==shape and z[key].dtype==dtype and np.isfinite(z[key]).all(),'Chunk shape/dtype/finiteness differs: '+key)
                for j,row in enumerate(rows):
                    index=c*20+j;expected=expected_interval(n,r,index,permutations,labels)
                    for key,value in expected.items():
                        if key!='parameters':require(row[key]==value,'Saved governing interval differs: '+key)
                    require(row['actual_step']==expected['end_step'] and row['initialization_stage'] is None,'Saved actual step/stage differs');close(row['context_time_ps'],expected['elapsed_time_ps'],'Actual Context clock differs',1e-6)
                    for key,rowkey in [('step','end_step'),('elapsed_time_ps','elapsed_time_ps'),('phase_code','phase_code'),('label_id','label_id'),('lambda_value','lambda_value'),('completed_sweeps_before_interval','completed_sweeps_before_interval')]:require(z[key][j]==row[rowkey],'NPZ/JSON interval differs: '+key)
                    require(np.array_equal(z['actual_parameters'][j],[expected['parameters'][key] for key in tempering.NAMES]),'NPZ complete globals differ')
                    ev=validate_vector(row,z['box_nm'][j],labels,expected['end_step'],expected['lambda_value'])
                    require(np.array_equal(z['U_k_kJ_mol'][j],ev) and z['actual_current_lambda_potential_kJ_mol'][j]==row['potential_kJ_mol'],'NPZ/JSON direct/current potentials differ')
                    g,v,cert=observe(row,z['solute_xyz_nm'][j],z['ion_xyz_nm'][j],z['box_nm'][j],geom,expected['parameters'],heavy,na_mask);structural_gate(row)
                    a[r-1,index]=g['angles'];s[r-1,index]=v;f[r-1,index]=[g['flags'][key] for key in FLAGS]
                    li[r-1,index]=expected['label_id'];lam[r-1,index]=expected['lambda_value'];ap[r-1,index]=z['actual_parameters'][j];energies[r-1,index]=ev;ion_cert[r-1,index]=cert;planarity[r-1,index]=g['values']['C4_Psi5_planarity_rms_nm']
                    max_core_error=max(max_core_error,abs(row['core_direct_kJ_mol']-row['core_analytic_kJ_mol']))
                    if index>=400 and (index-400)%2==1:
                        sweep=sweeps[(index-400)//2]
                        require(np.array_equal(ev,sweep['energy_matrix_resident_rows_label_columns'][r-1]) and row['direct_energy_vector']['state_identity']==sweep['pre_state_identities'][r-1],'Endpoint vector/full-state cache does not match saved frame')
                    step=expected['end_step']
                    if step%50000==0:
                        full_steps.append(step)
                        with np.load(rf/'full_snapshots'/f'full_{step:07d}.npz',allow_pickle=False) as full:
                            state_arrays(full)
                            require(np.array_equal(full['xyz_nm'][:382],z['solute_xyz_nm'][j]) and np.array_equal(full['xyz_nm'][5521:5596],z['ion_xyz_nm'][j]) and np.array_equal(full['box_nm'],z['box_nm'][j]),'Full archive differs from pre-sweep RNA/ion/box')
                            done=(step-200000)//1000 if step>200000 else 0;postlabel=int(permutations[done,r-1]) if done else r;postlam=labels[postlabel-1]['lambda'] if step>200000 else lambda_at_start(step-500,labels[postlabel-1]['lambda'])
                            require(int(full['step'])==step and int(full['label_id'])==postlabel and int(full['completed_sweeps'])==done and bool(full['post_sweep'])==(step>200000) and int(full['phase_code'])==(2 if step>200000 else 1) and float(full['lambda_value'])==postlam,'Full archive post-sweep/ramp semantics differ')
                            require(np.array_equal(full['actual_parameters'],[tempering.parameters(postlam)[key] for key in tempering.NAMES]),'Full archive actual globals differ')
                            validate_identity(row['direct_energy_vector']['state_identity'],step,arrays=full)
                            if step==2200000:
                                with np.load(rf/'final_state.npz',allow_pickle=False) as final:
                                    state_arrays(final);require(all(np.array_equal(final[key],full[key]) for key in ('xyz_nm','velocities_nm_ps','box_nm')),'Final state/full archive differs')
                                    state_xml(rf/'final_state.xml',final,expected_time=2200.,expected_parameters=tempering.parameters(postlam))
        require(len(full_steps)==44 and len(list((rf/'full_snapshots').glob('full_*.npz')))==44,'Full archive count differs')
        wanted=[f'checkpoint_{step:07d}.bin' for step in list(range(250000,2000001,250000))+[2200000]]
        require(sorted(path.name for path in (rf/'checkpoints').glob('*.bin'))==sorted(wanted),'Checkpoint archive set differs')
        print(f'Captured REST2 network {n} resident {r}: 4400/4400 frames and ion certificates',flush=True)
    require(network_report['final_permutation']==permutations[-1].tolist(),'Network final permutation differs')
    np.savez_compressed(output/f'network_{n:02d}_all_descriptors.npz',angles_deg=a,scalars=s,flags=f,label_id=li,lambda_value=lam,actual_parameters=ap,
        elapsed_time_ps=times,phase_code=np.tile(np.r_[np.ones(400,np.int8),np.full(4000,2,np.int8)],(14,1)),U_k_kJ_mol=energies,
        ion_periodic_certificate=ion_cert,C4_Psi5_planarity_rms_nm=planarity,
        base_planarity_rms_nm=s[:,:,[SCALARS.index(name) for name in diagnostics.PLANARITY_NAMES[:12]]],permutation_after_sweep=permutations)
    print(f'Analyzing REST2 network {n}: fixed windows, reference returns and direct-energy support',flush=True)
    result=diagnostics.analyze_network(a,s,f,li,times,energies,SCALARS,FLAGS,geom.labels,labels)
    result.update(network_id=n,source_history='All residents initialized from A' if n==1 else 'Odd H_D/even H_L residents',initialization=initial,
        preparation=preparation(a,s,f,geom.labels),exchange=exchange_summary,capture_maximum_errors=dict(core_direct_analytic_kJ_mol=max_core_error),
        ion_periodic_certificates=dict(frames=61600,all_certified=True,maximum_search_radius=int(ion_cert[:,:,0].max()),minimum_margin_nm=float(ion_cert[:,:,2].min())))
    return result,mapping

def compare_networks(networks):
    windows={}
    for name in diagnostics.WINDOWS:
        views={}
        for view in ('all_labels','reference'):
            rows=[n['windows'][name] if view=='all_labels' else n['windows'][name]['reference_observations'] for n in networks]
            bins=[{b['bin_key']:b for b in row['packing_bins']['occupied_bins']} for row in rows]
            keys=sorted(set(bins[0])|set(bins[1]),key=lambda k:tuple(map(int,k.split('_'))))
            views[view]=dict(bins=[dict(bin_key=k,network_01=bins[0].get(k),network_02=bins[1].get(k),shared=k in bins[0] and k in bins[1]) for k in keys],
                shared_bin_count=len(set(bins[0])&set(bins[1])),network_01_exclusive=sorted(set(bins[0])-set(bins[1])),network_02_exclusive=sorted(set(bins[1])-set(bins[0])))
        windows[name]=views
    return dict(fixed_windows=windows,interpretation='Separate histories and reference/all-label views. Every occupied tail retained; no pooling, significance claim or automatic agreement. Network2 parity identifies H_D/H_L source residents; shared coarse packing does not establish identical geometry.')

def analysis_dependencies():
    pins={ROOT/'alchemy_analysis/mbar.py':'5a11b9cc619830315b6ed63b1c4ad9d084472f49a19683bd59c7c4d6960901e8',
        Path(source_manifest.__file__):'691382067a0f4f38436b55a77d2888748d3dc95fccbd7702095c5bfb3ea008b4',
        REFERENCE_METADATA:'c375ef2dae69f4182c5a4446d0f175982398f967ff7c8da711cf5fa16f6be36f',
        Path(geometry.__file__):'c68b8dd23ff4f88c2d812e417d9d9146264082147e3d7865fe740e048f8d12ca',
        Path(diagnostics.stable.__file__):'04705719a3a942da1e5629cb0549f84f348b072383ff54c20d444034e0ce80ce',
        Path(tempering.__file__):'0653d3e45e203c4b39fe9a9542c6907aaaf72dec33856cfd3ec4699824a6d480',
        Path(exchange.__file__):'12594fb8584fff87f629c34c65eb4d6f1ca7c4b6a60efe730230b0750bd14cfd',**geometry.PINS}
    for path,digest in pins.items():require(sha(path)==digest,'Frozen analysis dependency changed: '+str(path))
    return {str(path):sha(path) for path in [Path(__file__),HERE/'ANALYSIS_PLAN.txt',HERE/'BASE_PLANARITY_ADDENDUM.txt',Path(diagnostics.__file__),*pins]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--report-sha256',required=True)
    parser.add_argument('--producer-sha256',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve();require(output.parent==HERE and not output.exists(),'Use a fresh output directory in this analysis package')
    codehashes=analysis_dependencies()
    root,report,summary,reports=complete_report(args.report,args.report_sha256,args.producer_sha256)
    model, model_digest = source_manifest.load_manifest(MODEL)
    sources = {}
    inputhashes = {str(MODEL):model_digest, str(args.report.resolve()):args.report_sha256}
    require(sha(SYSTEM)==tempering.BASE_SHA256,'Common model/source identity differs')
    for path,digest in model['artifact_sha256'].items():require(sha(path)==digest,'Packaged source changed: '+path)
    inputhashes.update(model['artifact_sha256']);inputhashes.update(report['source_and_code_sha256']);inputhashes.update(report['artifact_sha256'])
    for item,network in zip(report['networks'],reports):inputhashes[item['path']]=item['sha256'];inputhashes.update(network['artifact_sha256'])
    release=read(root/'release.json')
    inputhashes.update(release['analysis_files_sha256'])
    require(all(release['analysis_files_sha256'].get(path)==digest for path,digest in codehashes.items()),'Release does not bind every analysis dependency')
    for source in model['sources']:
        path=Path(source['coordinates_archive'])
        if source['id']=='A':values=dict(xyz_nm=np.load(path,allow_pickle=False),box_nm=np.load(path.with_name('box_nm.npy'),allow_pickle=False))
        else:
            with np.load(path,allow_pickle=False) as z:values={key:z[key].copy() for key in ('xyz_nm','box_nm')}
        require(values['xyz_nm'].shape==(5596,3) and values['box_nm'].shape==(3,3),'Source shapes differ');sources[source['id']]=values
    top=app.PDBFile(str(TOPOLOGY)).topology;atoms=list(top.atoms())
    heavy=np.asarray([a.index for a in atoms[:382] if a.element.symbol!='H'],int)
    ions=atoms[5521:5596];na_mask=np.asarray([a.element.symbol=='Na' for a in ions],bool)
    require(len(heavy)==251 and len(ions)==75 and sum(na_mask)==43 and all(a.element.symbol in ('Na','Cl') for a in ions),'Ion/heavy identity differs')
    geom=geometry.Geometry(TOPOLOGY,SYSTEM,sources['A']['xyz_nm']);output.mkdir()
    try:
        networks=[];mapping=[]
        for n in (1,2):
            result,frames=network_capture(root,n,summary,reports[n-1],geom,sources,heavy,na_mask,output);networks.append(result);mapping+=frames
            write(output/f'network_{n:02d}_diagnostics.json',result)
        write(output/'labels.json',dict(angle_labels=geom.labels,scalar_names=SCALARS,flag_names=FLAGS,parameter_names=tempering.NAMES,fixed_labels=summary['labels'],
            array_axes=['resident_id_1_to_14','frame_index_0_to_4399','descriptor'],phase_indices=dict(preparation=[0,400],stationary=[400,4400]),
            ion_indices=list(range(5521,5596)),RNA_heavy_indices=heavy.tolist(),Na_mask=na_mask.tolist(),ion_certificate_names=diagnostics.ION_CERTIFICATE_NAMES,
            ion_certificate='Centered fractional displacement; enumerated integer cubes R1..6; certified outside bound sigma_min(B)*(R+.5) exceeds every pairwise minimum by >1e-10 nm.',
            permutation_after_sweep='row0 initial labels; rows1..2000 committed sweep labels; endpoint observations use the preceding row',
            energies='U_k_kJ_mol is the saved direct full14 total-potential vector; reference_U1 is column0; reduced potentials beta*(U_k-U_1). No packing formula or energy interpolation.',
            reference_series='All lambda1 observations, potentially different residents; never a molecular trajectory',
            planarity_columns=['C4','Psi5'],base_planarity_columns=[dict(residue_number=i+1,residue_name=r.name,ring_atoms=9 if r.name in ('A','G') else 6) for i,r in enumerate(list(top.residues())[:12])],
            base_planarity='Frozen HairpinGeometry.plane on whole RNA with box=None; all12 ring plane RMS stored and summarized. No threshold, exclusion or new numerical gate.',
            periodic_self_images='Separate complete-cohort supplement required; this primary ion certificate is not RNA self-image or PME-energy certification.'))
        write(output/'frame_map.json',mapping);write(output/'cross_network_geometry.json',compare_networks(networks))
        require(len(mapping)==6160 and sum(row['frames'] for row in mapping)==123200,'All-frame mapping incomplete')
        for path,digest in codehashes.items():require(sha(path)==digest,'Analysis dependency changed during execution: '+path)
        for path,digest in inputhashes.items():require(sha(path)==digest,'Bound input changed during execution: '+path)
        artifacts={str(path):sha(path) for path in output.iterdir() if path.is_file()}
        answer=dict(status=RESULT,created_utc=datetime.now(timezone.utc).isoformat(),source_report=str(args.report.resolve()),source_report_sha256=args.report_sha256,
            producer_sha256=args.producer_sha256,analysis_code_sha256=codehashes,input_sha256=inputhashes,
            networks=[dict(network_id=n,path=str(output/f'network_{n:02d}_diagnostics.json')) for n in (1,2)],counts=COUNTS,
            artifact_sha256=artifacts,thermodynamic_odds=None,regional_ratio=None,equilibrium_confidence_interval=None,
            ion_certificate=dict(frames=123200,all_certified=True,maximum_radius=max(n['ion_periodic_certificates']['maximum_search_radius'] for n in networks),minimum_margin_nm=min(n['ion_periodic_certificates']['minimum_margin_nm'] for n in networks)),
            scope='Complete descriptive REST2 feasibility only. Histories remain separate; reference observations and resident paths are distinct. No equilibrium populations, rates, chemical result or finite-size independence. Periodic RNA self-image supplement remains separate.')
        write(output/'analysis.json',answer);print(json.dumps(dict(status=RESULT,path=str(output/'analysis.json'),sha256=sha(output/'analysis.json'))),flush=True)
    except BaseException as error:
        write(output/'analysis_failure.json',dict(status='FAILED_ANALYSIS_INCOMPLETE_NO_SCIENTIFIC_RESULT',error=repr(error)));raise

if __name__=='__main__':main()
