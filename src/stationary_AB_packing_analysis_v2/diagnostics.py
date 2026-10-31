"""Pure observed-support diagnostics for one complete stationary packing network.

No pooled networks, pseudocounts, bootstrap, confidence intervals or regional odds.
Kish ESS below describes weight concentration, never independent sample counts.
"""
from pathlib import Path
import math,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from alchemy_analysis.mbar import solve_mbar,logsumexp

R_KJ=0.00831446261815324
BETA=1./(R_KJ*310.15)
WINDOWS={'stationary_all':(400,4400),'stationary_first_half':(400,2400),
         'stationary_second_half':(2400,4400)}
WINDOWS.update({f'stationary_block_{i+1:02d}':(400+500*i,900+500*i) for i in range(8)})
ANGLE_NAMES=('nu05','nu15','nu25','nu35','nu45','epsilon4','zeta4','alpha5','gamma5','delta5','chi5','chi8')
REQUIRED_SCALARS=('q_nm','d57_nm','d58_nm','C4_Psi5_normal_angle_deg','C4_Psi5_offset_nm',
    'sugar_a_deg','sugar_b_deg','sugar_amplitude_deg','sugar_fit_rms_deg')
OPTIONAL_SCALARS=('DA_nm','HA_nm','DHA_deg','HN1_A3H3prime_nm','C7_H4prime_G9_H8_nm','C_contact_nm',
    'C4_Psi5_centroid_nm','C4_Psi5_plane_height_nm','stem_10N3_3N1','stem_3N6_10O4',
    'stem_9N1_4N3','stem_4N4_9O6','stem_9N2_4O2')
REQUIRED_FLAGS=('original_A','original_B','core_intact','donor','inside_C','G8_0to120')

def require(ok,message):
    if not ok:raise ValueError(message)

def linear_stats(x):
    x=np.asarray(x,float)
    return {'mean':float(x.mean()),'minimum':float(x.min()),'maximum':float(x.max()),
            'percentiles5_50_95':np.percentile(x,[5,50,95]).tolist()}

def circular_stats(x):
    z=np.mean(np.exp(1j*np.radians(x)))
    return {'mean_direction_deg':None if abs(z)<1e-12 else float(np.degrees(np.angle(z))),
            'resultant_length':float(abs(z))}

def compact_summary(angles,scalars,flags,scalar_names,flag_names,angle_names):
    n=len(angles)
    if not n:return {'n':0,'status':'NOT_OBSERVED_NO_GEOMETRIC_ESTIMATE'}
    return {'n':n,'angles':{name:circular_stats(angles[:,angle_names.index(name)]) for name in ANGLE_NAMES},
        'scalars':{name:linear_stats(scalars[:,scalar_names.index(name)]) for name in REQUIRED_SCALARS+OPTIONAL_SCALARS if name in scalar_names},
        'flag_counts':{name:int(flags[:,j].sum()) for j,name in enumerate(flag_names)}}

def regional_runs(code,times,global_offset=0):
    """Maximal consecutive observed A/B runs, explicitly censored at window edges."""
    runs=[];i=0;n=len(code)
    while i<n:
        if code[i]==0:i+=1;continue
        j=i+1
        while j<n and code[j]==code[i]:j+=1
        span=float(times[j-1]-times[i]);frames=j-i
        runs.append({'region':'A' if code[i]==1 else 'B','first_index':global_offset+i,'last_index':global_offset+j-1,
            'first_elapsed_ps':float(times[i]),'last_elapsed_ps':float(times[j-1]),'frames':frames,
            'sampled_span_ps':span,'qualifies_10ps_sampled_dwell':bool(frames>=21 and span>=10.-1e-9),
            'left_censored':i==0,'right_censored':j==n})
        i=j
    return runs

def transport(region_a,region_b,core,times,global_offset=0):
    """Continuous resident paths only. Core excursions annotate, never erase, passages."""
    require(region_a.shape==region_b.shape==core.shape==times.shape,'Transport array shape mismatch')
    require(not np.any(region_a&region_b),'Original A/B must be disjoint')
    require(np.all(core[region_a|region_b]),'Original regions require intact core at endpoints')
    residents=[];all_passages=[]
    for r in range(region_a.shape[0]):
        code=np.where(region_a[r],1,np.where(region_b[r],2,0));runs=regional_runs(code,times[r],global_offset)
        passages=[];last_code=0;last_index=None
        for i,current in enumerate(code):
            if not current:continue
            if last_code and current!=last_code:
                bad=int(np.count_nonzero(~core[r,last_index:i+1]))
                event={'resident_id':r+1,'direction':'A_to_B' if last_code==1 else 'B_to_A',
                    'last_origin_index':global_offset+last_index,'first_destination_index':global_offset+i,
                    'last_origin_elapsed_ps':float(times[r,last_index]),'first_destination_elapsed_ps':float(times[r,i]),
                    'sampled_passage_span_ps':float(times[r,i]-times[r,last_index]),
                    'intervening_nonregional_frames':i-last_index-1,'core_violating_frames_in_passage':bad,
                    'sampled_path_core_safe':bad==0}
                passages.append(event);all_passages.append(event)
            last_code=int(current);last_index=i
        counts={direction:sum(p['direction']==direction for p in passages) for direction in ('A_to_B','B_to_A')}
        residents.append({'resident_id':r+1,'initial_observed_region':{0:'unassigned',1:'A',2:'B'}[int(code[0])],
            'regional_observed_frames':{'A':int(region_a[r].sum()),'B':int(region_b[r].sum())},
            'regional_entries_excluding_left_censored':{name:sum(x['region']==name and not x['left_censored'] for x in runs) for name in ('A','B')},
            'runs':runs,'passages':passages,'passage_counts':counts,
            'reciprocal_resident_passages':all(counts[d]>0 for d in counts),
            'qualifying_sampled_dwells':{name:sum(x['region']==name and x['qualifies_10ps_sampled_dwell'] for x in runs) for name in ('A','B')}})
    directions={d:sum(x['direction']==d for x in all_passages) for d in ('A_to_B','B_to_A')}
    safe={d:sum(x['direction']==d and x['sampled_path_core_safe'] for x in all_passages) for d in directions}
    return {'residents':residents,'passage_counts':directions,'core_safe_passage_counts':safe,
        'core_excursion_passage_counts':{d:directions[d]-safe[d] for d in directions},
        'reciprocal_passages_any_continuous_residents':all(x>0 for x in directions.values()),
        'residents_with_reciprocal_passages':[x['resident_id'] for x in residents if x['reciprocal_resident_passages']],
        'interpretation':'Sampled resident-coordinate passages, not rates. Window-edge censoring can omit cross-window passages; all-stationary chronology is authoritative. Core excursions are retained and annotated.'}

def label_visits(labels,times):
    out=[]
    for r in range(len(labels)):
        visits=[]
        for label in range(1,15):
            mask=labels[r]==label;indices=np.flatnonzero(mask)
            visits.append({'label_id':label,'frames':int(mask.sum()),
                'first_elapsed_ps':float(times[r,indices[0]]) if len(indices) else None,
                'last_elapsed_ps':float(times[r,indices[-1]]) if len(indices) else None,
                'entries_excluding_left_censored':int(np.count_nonzero(mask[1:]&~mask[:-1]))})
        out.append({'resident_id':r+1,'label_changes':int(np.count_nonzero(np.diff(labels[r]))),
                    'distinct_labels':int(len(np.unique(labels[r]))),'visits':visits})
    return {'residents':out,'interpretation':'Label visits are not structural transport; no coordinate paths are spliced by label.'}

def graph_components(overlap,threshold):
    adjacent=(overlap>threshold)|(overlap.T>threshold);remaining=set(range(len(overlap)));groups=[]
    while remaining:
        start=min(remaining);remaining.remove(start);stack=[start];group=[]
        while stack:
            i=stack.pop();group.append(i+1)
            new=remaining.intersection(np.flatnonzero(adjacent[i]).tolist())
            remaining.difference_update(new);stack.extend(sorted(new))
        groups.append(sorted(group))
    return groups

def mbar_diagnostics(d57,d58,label_ids,region_a,region_b,fixed_labels,transport_result):
    """Bias-only MBAR; no regional ratio or thermodynamic odds is calculated."""
    x=np.asarray(d57,float).ravel();y=np.asarray(d58,float).ravel();origin=np.asarray(label_ids).ravel()
    counts=np.bincount(origin,minlength=15)[1:15]
    raw_counts={'A':int(np.count_nonzero(region_a)),'B':int(np.count_nonzero(region_b))}
    blockers=[]
    for name,n in raw_counts.items():
        if n==0:blockers.append('region_'+name+'_not_observed')
    if not transport_result['reciprocal_passages_any_continuous_residents']:blockers.append('no_reciprocal_continuous_resident_AB_transport')
    if not transport_result['residents_with_reciprocal_passages']:blockers.append('no_single_resident_observed_both_passage_directions')
    result={'status':'OBSERVED_SUPPORT_DIAGNOSTIC_ONLY','counts_by_label':counts.tolist(),'raw_region_counts':raw_counts,
        'thermodynamic_odds':None,'regional_ratio':None,'odds_suppression':'Always omitted in this feasibility report.',
        'support_blockers':blockers,'uncertainty':'No CI, bootstrap or statistical-inefficiency correction. Kish ESS is weight concentration only.'}
    if np.any(counts==0):
        result.update(status='NORMALIZER_NOT_ATTEMPTED_MISSING_LABEL_SAMPLES',regions={name:{'n':n,'status':'NO_NORMALIZER'} for name,n in raw_counts.items()});return result
    u=np.asarray([BETA*(.5*100.*(x-float(label['c57_nm']))**2+.5*100.*(y-float(label['c58_nm']))**2) for label in fixed_labels])
    try:fit=solve_mbar(u,counts,tol=1e-10,maxiter=10000)
    except (ValueError,RuntimeError,FloatingPointError) as error:
        result.update(status='NORMALIZER_FAILED_NO_REGIONAL_ESTIMATE',error=repr(error),regions={name:{'n':n,'status':'NO_NORMALIZER'} for name,n in raw_counts.items()});return result
    f=fit['f_k'];den=logsumexp(np.log(counts)[:,None]+f[:,None]-u,axis=0)
    log_weights=-den;log_total=float(logsumexp(log_weights,axis=0))
    regions={}
    for name,mask in [('A',region_a),('B',region_b)]:
        selected=np.asarray(mask,bool).ravel();n=int(selected.sum())
        if not n:
            regions[name]={'n':0,'status':'NOT_OBSERVED_NO_POSITIVE_WEIGHT_OR_FINITE_REGIONAL_ESTIMATE',
                'log_contribution_relative_label1':None,'effective_weight_count':None,'maximum_normalized_regional_weight':None}
            continue
        logs=log_weights[selected];total=float(logsumexp(logs,axis=0));normalized=np.exp(logs-total)
        regions[name]={'n':n,'status':'OBSERVED_SUPPORT_REGIONAL_CONTRIBUTION_ONLY',
            'log_contribution_relative_label1':total,'observed_support_normalized_weight_mass':float(np.exp(total-log_total)),
            'effective_weight_count':float(1./np.sum(normalized**2)),
            'maximum_normalized_regional_weight':float(normalized.max()),
            'resident_sample_counts':np.count_nonzero(mask,axis=1).tolist(),
            'interpretation':'Finite observed-region weight sum in MBAR gauge f(label1)=0; not a validated probability or equilibrium regional integral.'}
    weights=fit['weights_nk'];normalized=weights/weights.sum(axis=0)
    components={str(t):graph_components(fit['overlap_matrix'],t) for t in (1e-12,1e-8)}
    if any(len(x)>1 for x in components.values()):blockers.append('numerically_disconnected_overlap_at_reported_threshold')
    if fit['overlap_spectral_gap']<=1e-8:blockers.append('overlap_spectral_gap_at_or_below_1e-8_numerical_flag')
    result.update(f_k=f.tolist(),overlap_matrix=fit['overlap_matrix'].tolist(),overlap_eigenvalues=fit['overlap_eigenvalues'].tolist(),
        overlap_spectral_gap=fit['overlap_spectral_gap'],overlap_components=components,
        effective_weight_count_by_state=fit['effective_sample_size_by_state'].tolist(),
        maximum_normalized_weight_by_state=normalized.max(axis=0).tolist(),
        iterations=fit['iterations'],fixed_point_residual=fit['fixed_point_residual'],
        maximum_weight_normalization_error=fit['maximum_weight_normalization_error'],regions=regions,
        common_target_observed_weight_logsum=log_total,
        numerical_threshold_note='Graph thresholds and spectral-gap flag describe numerical support only; passing them cannot establish configurational mixing.')
    return result

def packing_bins(angles,scalars,flags,labels,scalar_names,flag_names,angle_names,resident_ids=None):
    x=scalars[:,scalar_names.index('d57_nm')];y=scalars[:,scalar_names.index('d58_nm')]
    require(np.all(x>=0.) and np.all(y>=0.),'Packing distances must be nonnegative')
    bins=np.floor(np.column_stack([x,y])*10.).astype(np.int64)
    unique,inverse,counts=np.unique(bins,axis=0,return_inverse=True,return_counts=True)
    if resident_ids is not None:
        resident_ids=np.asarray(resident_ids)
        require(resident_ids.shape==x.shape and resident_ids.dtype.kind in 'iu'
            and np.all((resident_ids>=1)&(resident_ids<=14)),'Wrong flat resident mapping')
    result=[]
    for j,((i57,i58),n) in enumerate(zip(unique,counts)):
        mask=inverse==j
        record={'bin_key':f'{i57}_{i58}','bin_indices':[int(i57),int(i58)],
            'lower_edges_nm':[float(i57/10.),float(i58/10.)],'upper_edges_nm':[float((i57+1)/10.),float((i58+1)/10.)],
            'n':int(n),'label_counts':np.bincount(labels[mask],minlength=15)[1:15].tolist(),
            'geometry':compact_summary(angles[mask],scalars[mask],flags[mask],scalar_names,flag_names,angle_names)}
        if resident_ids is not None:
            record['resident_counts']=np.bincount(resident_ids[mask],minlength=15)[1:15].tolist()
            record['by_resident_parity']={}
            for name,parity in [('odd',1),('even',0)]:
                chosen=mask&(resident_ids%2==parity)
                record['by_resident_parity'][name]=compact_summary(angles[chosen],scalars[chosen],flags[chosen],scalar_names,flag_names,angle_names)
            record['parity_interpretation']='Resident IDs, not inferred source states. Network2 odd=H_D/even=H_L; network1 all residents start from A.'
        result.append(record)
    return {'width_nm':.10,'anchor_nm':0.,'assignment':'floor(distance_nm*10); lower inclusive, upper exclusive; no upper truncation',
        'occupied_bins':result,'count_sum':int(sum(x['n'] for x in result)),
        'interpretation':'Coarse diagnostic conditioning only; residual distances and hidden geometry remain. Exclusive bins retained; networks never pooled.'}

def analyze_network(angles,scalars,flags,label_ids,elapsed_ps,scalar_names,flag_names,angle_labels,fixed_labels):
    angles=np.asarray(angles);scalars=np.asarray(scalars);flags=np.asarray(flags);label_ids=np.asarray(label_ids);elapsed_ps=np.asarray(elapsed_ps)
    scalar_names=list(scalar_names);flag_names=list(flag_names);angle_names=[a['name'] if isinstance(a,dict) else a for a in angle_labels]
    require(angles.shape==(14,4400,84) and scalars.shape==(14,4400,len(scalar_names))
        and flags.shape==(14,4400,len(flag_names)) and label_ids.shape==elapsed_ps.shape==(14,4400),'Complete14resident4400frame arrays required')
    require(flags.dtype==np.bool_ and label_ids.dtype.kind in 'iu','Flags must be bool and labels integer')
    require(all(np.isfinite(x).all() for x in (angles,scalars,elapsed_ps)),'Nonfinite geometry or time')
    require(len(set(scalar_names))==len(scalar_names) and len(set(flag_names))==len(flag_names)
        and len(set(angle_names))==len(angle_names)==84,'Duplicate/missing names')
    require(set(REQUIRED_SCALARS)<=set(scalar_names) and set(REQUIRED_FLAGS)<=set(flag_names) and set(ANGLE_NAMES)<=set(angle_names),'Required descriptor missing')
    require(np.max(abs(elapsed_ps-np.arange(1,4401)[None,:]*.5))<=1e-6,'Half-ps elapsed clock differs')
    require(np.array_equal(np.sort(label_ids,axis=0),np.tile(np.arange(1,15)[:,None],(1,4400))),'Each observation must contain complete label permutation')
    require(len(fixed_labels)==14,'Exactly14fixed labels required')
    for i,label in enumerate(fixed_labels):
        identity=label.get('id',label.get('label_id',i+1));require(identity==i+1,'Fixed label order/ID differs')
        require(all(math.isfinite(float(label[k])) for k in ('c57_nm','c58_nm')),'Nonfinite label center')
        require(float(label.get('k57',label.get('k57_kJ_mol_nm2',100.)))==100.
            and float(label.get('k58',label.get('k58_kJ_mol_nm2',100.)))==100.,'Fixed packing stiffness must100')
    fidx={n:flag_names.index(n) for n in flag_names};a_all=flags[:,:,fidx['original_A']];b_all=flags[:,:,fidx['original_B']];core_all=flags[:,:,fidx['core_intact']]
    require(not np.any(a_all&b_all) and np.all(core_all[a_all|b_all]),'Original regional/core definitions inconsistent')
    result={'status':'COMPLETE_ONE_NETWORK_OBSERVED_SUPPORT_DIAGNOSTICS_NOT_EQUILIBRIUM',
        'input_counts':{'residents':14,'all_frames':61600,'preparation_frames':5600,'stationary_frames':56000},
        'fixed_labels':fixed_labels,'beta_mol_kJ':BETA,'windows':{},'thermodynamic_odds':None,'regional_ratio':None,
        'interpretation':'One network only. No pooling, rate, PMF, equilibrium probability, confidence interval or automatic convergence decision.'}
    for name,(start,stop) in WINDOWS.items():
        aa=angles[:,start:stop];ss=scalars[:,start:stop];ff=flags[:,start:stop];ll=label_ids[:,start:stop];tt=elapsed_ps[:,start:stop]
        a=ff[:,:,fidx['original_A']];b=ff[:,:,fidx['original_B']];core=ff[:,:,fidx['core_intact']]
        tr=transport(a,b,core,tt,start)
        flat_a=aa.reshape(-1,84);flat_s=ss.reshape(-1,len(scalar_names));flat_f=ff.reshape(-1,len(flag_names));flat_l=ll.ravel()
        def summary(mask):return compact_summary(flat_a[mask],flat_s[mask],flat_f[mask],scalar_names,flag_names,angle_names)
        groups={'A':a.ravel(),'B':b.ravel(),'unassigned':(~(a|b)).ravel(),'core_violating':(~core).ravel(),
            'donor_present':flat_f[:,fidx['donor']],'donor_absent':~flat_f[:,fidx['donor']],
            'G8_0to120':flat_f[:,fidx['G8_0to120']],'G8_other':~flat_f[:,fidx['G8_0to120']]}
        out={'slice_indices':[start,stop],'stationary_time_interval_ps':[.5*(start-400),.5*(stop-400)],
            'interval_convention':'left open, right closed','n':len(flat_a),'transport':tr,'label_visits':label_visits(ll,tt),
            'geometry':summary(np.ones(len(flat_a),bool)),'by_region_and_contact':{g:summary(mask) for g,mask in groups.items()},
            'by_label':{str(j):summary(flat_l==j) for j in range(1,15)},
            'normalizer':mbar_diagnostics(ss[:,:,scalar_names.index('d57_nm')],ss[:,:,scalar_names.index('d58_nm')],ll,a,b,fixed_labels,tr),
            'packing_bins':packing_bins(flat_a,flat_s,flat_f,flat_l,scalar_names,flag_names,angle_names,
                resident_ids=np.repeat(np.arange(1,15),stop-start))}
        if name=='stationary_all':
            out['by_resident']={str(j+1):compact_summary(aa[j],ss[j],ff[j],scalar_names,flag_names,angle_names) for j in range(14)}
        result['windows'][name]=out
    coverage={}
    for region in ('A','B'):
        blocks=[i+1 for i in range(8) if result['windows'][f'stationary_block_{i+1:02d}']['by_region_and_contact'][region]['n']>0]
        coverage[region]={'stationary_blocks_with_observations':blocks,'number_of_blocks':len(blocks),
            'only_one_block':len(blocks)==1,'absent':not blocks}
        if len(blocks)<=1:result['windows']['stationary_all']['normalizer']['support_blockers'].append('region_'+region+'_observed_in_at_most_one_fixed250ps_block')
    result['regional_block_support']=coverage
    result['requires_scientific_review']=['Compare separate networks, source resident histories and common-bin hidden geometry.',
        'Check persistent scaffold damage, outer-tail accumulation and weight domination; no numerical threshold guarantees feasibility.',
        'Core-excursion passages remain part of the common finite-wall target and do not automatically invalidate regional normalizers.']
    return result
