"""Bounded prospective fixtures only: no Context, energies, MD or MBAR fit."""
from pathlib import Path
from itertools import product
import argparse,ast,copy,json,math,sys,tempfile
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from rest2_rna_ions_v1 import analyze as a,diagnostics as d,tempering

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();a.require(out.parent==HERE and not out.exists(),'Fresh analysis fixture report required')
    checks=[]
    def check(ok,name):a.require(ok,name);checks.append(name)
    def rejects(fn,name):
        try:fn()
        except ValueError:checks.append(name);return
        raise AssertionError(name+' failed to reject')
    try:
        pins=a.analysis_dependencies()
        labels=[dict(id=i+1,effective_temperature_K=310.15*(600/310.15)**(i/13),**{'lambda':(310.15/600)**(i/13)}) for i in range(14)]
        b=np.array([[4.,0,0],[0,4.,0],[2.,2.,2.82842712474619]])
        fractional=np.array([[.49,.49,.49],[-.5,.5,-.5],[.1,-.3,.2]])
        delta=fractional@b;nearest,certificate=d.periodic_nearest(delta,b)
        enumerated=np.array([min(np.linalg.norm(row+np.asarray(shift)@b) for shift in product(range(-4,5),repeat=3)) for row in delta])
        check(np.allclose(nearest,enumerated,atol=1e-12,rtol=0),'Triclinic nearest agrees with independent729-shift enumeration')
        check(nearest[0]<np.linalg.norm(delta[0])-1.,'Fractional rounding alone is a wrong nearest image in fixture')
        translated,_=d.periodic_nearest(delta+np.array([[3,-2,5],[-9,4,1],[5,2,-7]])@b,b)
        check(np.allclose(translated,nearest,atol=1e-12,rtol=0),'Arbitrary integer source translations preserve all nearest distances')
        check(certificate[2]>1e-10 and certificate[1]==certificate[4]*(certificate[0]+.5),'Outside-cube radius and singular-value bound close')
        rejects(lambda:d.periodic_nearest(delta,np.zeros((3,3))),'Singular box rejected')
        rejects(lambda:d.periodic_nearest(np.array([[np.nan,0.,0.]]),b),'Nonfinite displacement rejected')
        rna=np.zeros((382,3));ions=np.zeros((75,3));ions[:43,0]=.39;ions[43:,0]=.61
        values,_=d.ion_geometry(rna,ions,np.eye(3)*10,np.arange(251),np.arange(75)<43)
        check(values['Na_within_0_4nm_RNA_count']==43 and values['Na_within_0_6nm_RNA_count']==43 and values['Cl_within_0_4nm_RNA_count']==values['Cl_within_0_6nm_RNA_count']==0,'Fixed RNA ion-neighbor counts include every ion')
        check(abs(values['minimum_Na_Cl_nm']-.22)<1e-12 and values['Na_with_Cl_neighbor_0_35nm_count']==43 and values['Cl_with_Na_neighbor_0_35nm_count']==32,'Opposite-ion distances/counts use full43x32 pairs')
        energy=np.arange(14*4*14,dtype=float).reshape(14,4,14)
        u=d.reduced_potentials(energy);gauge=np.arange(56).reshape(14,4,1)*37.
        check(u.shape==(14,56) and np.array_equal(u[0],np.zeros(56)) and np.array_equal(u,d.reduced_potentials(energy+gauge)),'Direct U minus U1 orientation and sample-gauge invariance')
        check(np.allclose(u[:,17],d.BETA*(energy.reshape(-1,14)[17]-energy.reshape(-1,14)[17,0]),rtol=0,atol=0),'Resident-major vector column is preserved')
        perms=np.tile(np.arange(1,15),(2001,1));perms[1]=np.roll(perms[0],1)
        check(a.expected_interval(1,1,399,perms,labels)['lambda_value']==1. and a.expected_interval(1,14,200,perms,labels)['lambda_value']==labels[-1]['lambda'],'Preparation governing labels use interval start at100/200ps')
        check(a.expected_interval(1,1,401,perms,labels)['label_id']==1 and a.expected_interval(1,1,402,perms,labels)['label_id']==14,'Endpoint frame is pre-sweep; next interval uses committed labels')
        check(a.lambda_at_start(19500,labels[-1]['lambda'])==1. and a.lambda_at_start(99500,labels[-1]['lambda'])!=labels[-1]['lambda'] and a.lambda_at_start(100000,labels[-1]['lambda'])==labels[-1]['lambda'],'20/100ps schedule boundaries use start-of-interval parameters')
        n=50;aa=np.zeros((14,n),bool);bb=aa.copy();core=np.ones_like(aa);aa[0,:21]=True;bb[0,24:46]=True
        ll=np.tile(np.arange(1,15)[:,None],(1,n));ll[:,1::2]=np.roll(ll[:,1::2],1,axis=0)
        tt=np.tile(np.arange(n)*.5,(14,1));transport=d.transport(aa,bb,core,tt,ll,labels,400);episodes=d.reference_episodes(ll,aa,bb,tt,400)
        check(transport['residents'][0]['runs'][0]['qualifies_10ps_sampled_dwell'] and all(e['sampled_span_ps']<10 for e in episodes['episodes'] if e['resident_id']==1),'Continuous resident>=10ps run does not require a continuous-reference dwell')
        passage=transport['residents'][0]['passages'][0]
        check(passage['first_subsequent_reference_destination_region_observation']['frame_index']==424 and passage['destination_first_label_id']==1,'Passage reference-arrival annotation preserves chronology')
        class Planes:
            def __init__(self):self.calls=[]
            def plane(self,xyz,res,box):self.calls.append((res,box));return None,None,res*.001
        hairpin=Planes();planes=a.base_planarity(rna,hairpin)
        check(hairpin.calls==[(res,None) for res in range(1,13)] and np.array_equal(planes,np.arange(1,13)*.001),'All12 plane calls preserve residue order and whole-RNA box=None')
        scalar_names=list(a.SCALARS);angle_names=list(d.stable.ANGLE_NAMES);angle_names+=['unused_'+str(i) for i in range(84-len(angle_names))]
        ss=np.ones((2,len(scalar_names)));ff=np.ones((2,len(a.FLAGS)),bool)
        for i,name in enumerate(d.PLANARITY_NAMES):ss[:,scalar_names.index(name)]=[i*.001,i*.002]
        descriptive=d.compact_summary(np.zeros((2,84)),ss,ff,scalar_names,list(a.FLAGS),angle_names)
        check(len(descriptive['base_planarity'])==13 and descriptive['base_planarity']['base_12_planarity_rms_nm']['maximum']==.022,'Per-base summaries include maximum and percentiles without exclusion')
        from rest2_rna_ions_v1 import rest2_self_image_analyze as supplement
        old=ast.parse((HERE.parent/'stationary_AB_self_image_analysis_v2/analyze.py').read_text());new=ast.parse(Path(supplement.__file__).read_text())
        def function(tree,name):return ast.dump(next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name),include_attributes=False)
        check(all(function(old,name)==function(new,name) for name in ('topology','measure','validate_certificate','summary')),'Self-image topology/primitive validation/reconstruction functions unchanged from tested adapter')
        atom=SimpleNamespace(index=0,name='C',residue=SimpleNamespace(index=0,name='A'),element=SimpleNamespace(symbol='C'))
        fake=np.ones((14,4,len(supplement.SCALARS)))*2.;fake[0,1,0]=.9;fake[1,2,0]=1.2
        pairs=np.zeros((14,4,2),int);shifts=np.ones((14,4,3),int);flags=np.zeros((14,4,len(a.FLAGS)),bool);flags[:,:,list(a.FLAGS).index('core_intact')]=True
        ids=np.tile(np.arange(1,15)[:,None],(1,4));lambdas=np.array([row['lambda'] for row in labels])[ids-1]
        windows=supplement.WINDOWS;supplement.WINDOWS={'fixture':(0,4)}
        try:support=supplement.summarize(1,fake,pairs,shifts,flags,list(a.FLAGS),[atom],ids,lambdas)['fixture']
        finally:supplement.WINDOWS=windows
        check(support['groups']['all']['below_1nm']==1 and support['groups']['all']['at_or_below_1_25nm']==2 and support['reference_observations']['all']['frames']==4 and support['reference_observations']['all']['at_or_below_1_25nm']==1 and support['by_label']['2']['all']['at_or_below_1_25nm']==1,'Self-image label/reference/tail annotations retain every synthetic frame')
        # Two synthetic whole sweeps: first all rejected, second all accepted.
        # No runner import, native Context, energy evaluation or MD operation.
        with tempfile.TemporaryDirectory(prefix='rest2_analysis_fixture_',dir=HERE) as temp:
            folder=Path(temp);(folder/'sweeps').mkdir();rng=np.random.default_rng(20291999)
            a.write(folder/'rng_initial.json',rng.bit_generator.state);perm=list(range(1,15));events=[];summary=dict(labels=labels,edges=[list(x) for x in a.EDGES],exchange_rng_seeds={'1':20291999})
            for cycle in (1,2):
                matrix=np.full((14,14),1000. if cycle==1 else 0.);np.fill_diagonal(matrix,0.);before=perm.copy();identities=[]
                for resident in range(14):identities.append(dict(step=200000+1000*cycle,time_ps=200.+cycle,state_sha256={key:format(resident+cycle,'064x') for key in ('xyz_nm','velocities_nm_ps','box_nm')}))
                for edge,(li,lj) in enumerate(a.EDGES,1):
                    ii=perm.index(li);jj=perm.index(lj);e4=[float(matrix[ii,li-1]),float(matrix[ii,lj-1]),float(matrix[jj,li-1]),float(matrix[jj,lj-1])]
                    initial_rng=copy.deepcopy(rng.bit_generator.state);raw=float(rng.random());uniform=1.-raw;logu=math.log(uniform);loga=min(0.,d.BETA*(e4[0]+e4[3]-e4[1]-e4[2]));accepted=logu<=loga;prior=perm.copy()
                    if accepted:perm[ii],perm[jj]=perm[jj],perm[ii]
                    event=dict(network_id=1,cycle=cycle,edge_index=edge,event_index=len(events)+1,elapsed_time_ps=200.+cycle,stationary_time_ps=cycle,
                        stage='complete',pair_update_complete=True,full_pair_states_exactly_unchanged=True,labels=[li,lj],residents=[ii+1,jj+1],
                        permutation_before=prior,permutation_after=perm.copy(),energy_matrix_sha256=a.vector_sha(matrix),
                        energy_argument_order=['U_i_x_i','U_j_x_i','U_i_x_j','U_j_x_j'],total_energies_kJ_mol=e4,beta_mol_kJ=d.BETA,
                        cached_vector_sha256=[a.vector_sha(matrix[k]) for k in (ii,jj)],cached_state_identities=[identities[k] for k in (ii,jj)],
                        actual_pair_parameters_before=[a.params(labels,li),a.params(labels,lj)],actual_pair_parameters_after=[a.params(labels,perm[ii]),a.params(labels,perm[jj])],
                        rng_before=initial_rng,rng_after=copy.deepcopy(rng.bit_generator.state),uniform_raw_rng=raw,uniform=uniform,log_uniform=logu,log_acceptance=loga,
                        accepted=accepted,pair_writes_completed=[accepted,accepted]);events.append(event)
                a.write(folder/'sweeps'/f'sweep_{cycle:04d}.json',dict(network_id=1,cycle=cycle,elapsed_time_ps=200.+cycle,first_event_index=(cycle-1)*13+1,last_event_index=cycle*13,
                    permutation_before=before,permutation_after=perm.copy(),pre_state_identities=identities,post_state_identities=identities,
                    energy_matrix_sha256=a.vector_sha(matrix),energy_matrix_resident_rows_label_columns=matrix.tolist(),full_state_exactly_unchanged=True,no_propagation_during_sweep=True))
            eventpath=folder/'exchange_events.jsonl';eventpath.write_text(''.join(json.dumps(e)+'\n' for e in events));a.write(folder/'rng_final.json',rng.bit_generator.state);a.write(folder/'final_permutation.json',perm);a.write(folder/'exchange_pending.json',a.pending_projection(events[-1]))
            history,_,report=a.exchanges(folder,1,summary,cycles=2)
            check(report['attempts']==26 and report['accepted']==13 and history[-1].tolist()==perm,'Independent accepted/rejected synthetic sweeps replay PCG64/cache/permutation')
            check(a.read(folder/'exchange_pending.json')['stage']=='decision_before_pair_write','Terminal durable pending is prewrite, committed event is complete')
            mutated=copy.deepcopy(events);mutated[0]['total_energies_kJ_mol'][1]+=1.;eventpath.write_text(''.join(json.dumps(e)+'\n' for e in mutated))
            rejects(lambda:a.exchanges(folder,1,summary,cycles=2),'Wrong cached matrix energy rejected')
            mutated=copy.deepcopy(events);mutated[0]['uniform']+=.01;eventpath.write_text(''.join(json.dumps(e)+'\n' for e in mutated))
            rejects(lambda:a.exchanges(folder,1,summary,cycles=2),'Wrong RNG draw rejected')
        report=dict(status='PASS_PROSPECTIVE_REST2_ANALYSIS_PURE_FIXTURES_NO_CONTEXT',checks=checks,checks_passed=len(checks),analysis_files_sha256=pins,
            validator_sha256=a.sha(__file__),self_image_adapter_sha256=a.sha(supplement.__file__),Context_calls=0,energy_queries=0,MD_steps=0,MBAR_fits=0,certified_self_image_search_calls=0,
            scope='New capture semantics, certified ion geometry, direct-energy matrix and resident/reference distinctions only. Existing MBAR/geometry primitive tests were not repeated.')
        a.write(out,report);print(json.dumps(dict(status=report['status'],checks=len(checks),path=str(out),sha256=a.sha(out))))
    except BaseException as error:
        a.write(out,dict(status='FAILED_PROSPECTIVE_REST2_ANALYSIS_FIXTURES',completed_checks=checks,error=repr(error)));raise

if __name__=='__main__':main()
