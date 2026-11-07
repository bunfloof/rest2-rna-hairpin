"""Separate-history REST2 observed-support diagnostics; no equilibrium odds."""
from pathlib import Path
from itertools import product
import math,sys
import numpy as np

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from stationary_AB_packing_analysis_v2 import diagnostics as stable
from alchemy_analysis.mbar import solve_mbar,logsumexp

R_KJ=stable.R_KJ;BETA=stable.BETA;WINDOWS=stable.WINDOWS
ION_NAMES=('nearest_Na_RNA_heavy_nm','nearest_Cl_RNA_heavy_nm','minimum_Na_Cl_nm',
 'Na_within_0_4nm_RNA_count','Na_within_0_6nm_RNA_count','Cl_within_0_4nm_RNA_count','Cl_within_0_6nm_RNA_count',
 'Na_with_Cl_neighbor_0_35nm_count','Cl_with_Na_neighbor_0_35nm_count')
ION_CERTIFICATE_NAMES=('search_radius','outside_cube_lower_bound_nm','certificate_margin_nm','maximum_pair_minimum_nm','minimum_box_singular_value_nm')
PLANARITY_NAMES=tuple(f'base_{i:02d}_planarity_rms_nm' for i in range(1,13))+('maximum_base_planarity_rms_nm',)
require=stable.require

def periodic_nearest(displacements,box):
    """Exact pairwise nearest-image distances, with a finite triclinic bound.

    Fractional rounding only centers the search; it is never accepted as the
    nearest image without enumeration. Outside [-R,R]^3 the centered fractional
    difference has norm at least R+0.5, hence distance >=sigma_min(B)*(R+0.5).
    """
    d=np.asarray(displacements,np.float64);b=np.asarray(box,np.float64)
    require(d.ndim==2 and d.shape[1]==3 and len(d)>0 and b.shape==(3,3),'Invalid pair/box shape')
    require(np.isfinite(d).all() and np.isfinite(b).all() and np.linalg.det(b)>0,'Invalid pair/box values')
    frac=d@np.linalg.inv(b);frac-=np.rint(frac);centered=frac@b
    require(np.max(np.abs(frac))<=.5+1e-12,'Fractional centering differs')
    smallest=float(np.linalg.svd(b,compute_uv=False)[-1]);require(smallest>0,'Singular box')
    best=np.einsum('ij,ij->i',centered,centered)
    for radius in range(1,7):
        for shift in product(range(-radius,radius+1),repeat=3):
            if max(map(abs,shift))!=radius:continue
            delta=centered+np.asarray(shift)@b
            best=np.minimum(best,np.einsum('ij,ij->i',delta,delta))
        nearest=np.sqrt(best);largest=float(nearest.max());bound=smallest*(radius+.5)
        if bound>largest+1e-10:
            return nearest,np.array([radius,bound,bound-largest,largest,smallest],np.float64)
    raise ValueError('Uncertified ion nearest-image search after radius6; no frame omitted or repaired')

def ion_geometry(rna_xyz,ion_xyz,box,heavy_indices,na_mask):
    rna=np.asarray(rna_xyz);ions=np.asarray(ion_xyz);heavy=np.asarray(heavy_indices);na=np.asarray(na_mask,bool)
    require(rna.shape==(382,3) and ions.shape==(75,3) and heavy.shape==(251,) and na.shape==(75,) and na.sum()==43,'Wrong prospective RNA/ion identity')
    d_ir=ions[:,None,:]-rna[heavy][None,:,:];d_nc=ions[na,None,:]-ions[~na][None,:,:]
    flat=np.concatenate([d_ir.reshape(-1,3),d_nc.reshape(-1,3)])
    nearest,certificate=periodic_nearest(flat,box)
    per_ion=nearest[:75*251].reshape(75,251).min(axis=1);nc=nearest[75*251:].reshape(43,32)
    values=dict(nearest_Na_RNA_heavy_nm=float(per_ion[na].min()),nearest_Cl_RNA_heavy_nm=float(per_ion[~na].min()),minimum_Na_Cl_nm=float(nc.min()),
        Na_within_0_4nm_RNA_count=int(np.count_nonzero(per_ion[na]<=.4)),Na_within_0_6nm_RNA_count=int(np.count_nonzero(per_ion[na]<=.6)),
        Cl_within_0_4nm_RNA_count=int(np.count_nonzero(per_ion[~na]<=.4)),Cl_within_0_6nm_RNA_count=int(np.count_nonzero(per_ion[~na]<=.6)),
        Na_with_Cl_neighbor_0_35nm_count=int(np.count_nonzero(nc.min(axis=1)<=.35)),Cl_with_Na_neighbor_0_35nm_count=int(np.count_nonzero(nc.min(axis=0)<=.35)))
    return values,certificate

def compact_summary(angles,scalars,flags,scalar_names,flag_names,angle_names):
    result=stable.compact_summary(angles,scalars,flags,scalar_names,flag_names,angle_names)
    if len(angles):
        result['ion_geometry']={name:stable.linear_stats(scalars[:,scalar_names.index(name)]) for name in ION_NAMES}
        result['base_planarity']={name:stable.linear_stats(scalars[:,scalar_names.index(name)]) for name in PLANARITY_NAMES}
    return result

def packing_bins(angles,scalars,flags,labels,scalar_names,flag_names,angle_names,resident_ids):
    # Preserve the exact established 0.1-nm all-tail bin assignment and hidden
    # geometry, while adding the prospective ion summaries to every subset.
    result=stable.packing_bins(angles,scalars,flags,labels,scalar_names,flag_names,angle_names,resident_ids)
    xy=np.floor(scalars[:,[scalar_names.index('d57_nm'),scalar_names.index('d58_nm')]]*10.).astype(np.int64)
    for record in result['occupied_bins']:
        mask=np.all(xy==record['bin_indices'],axis=1)
        record['geometry']['ion_geometry']={name:stable.linear_stats(scalars[mask,scalar_names.index(name)]) for name in ION_NAMES}
        record['geometry']['base_planarity']={name:stable.linear_stats(scalars[mask,scalar_names.index(name)]) for name in PLANARITY_NAMES}
        for name,parity in (('odd',1),('even',0)):
            selected=mask&(resident_ids%2==parity)
            if selected.any():
                record['by_resident_parity'][name]['ion_geometry']={key:stable.linear_stats(scalars[selected,scalar_names.index(key)]) for key in ION_NAMES}
                record['by_resident_parity'][name]['base_planarity']={key:stable.linear_stats(scalars[selected,scalar_names.index(key)]) for key in PLANARITY_NAMES}
    return result

def transport(region_a,region_b,core,times,label_ids,fixed_labels,global_offset):
    result=stable.transport(region_a,region_b,core,times,global_offset)
    lambdas=np.array([row['lambda'] for row in fixed_labels])
    for resident in result['residents']:
        r=resident['resident_id']-1;ids=label_ids[r];tt=times[r]
        codes=np.where(region_a[r],1,np.where(region_b[r],2,0))
        for run in resident['runs']:
            start=run['first_index']-global_offset;stop=run['last_index']-global_offset+1;labels=ids[start:stop]
            run.update(label_counts=np.bincount(labels,minlength=15)[1:15].tolist(),reference_label_frames=int(np.count_nonzero(labels==1)),
                lambda_minimum=float(lambdas[labels-1].min()),lambda_maximum=float(lambdas[labels-1].max()))
        for passage in resident['passages']:
            start=passage['last_origin_index']-global_offset;stop=passage['first_destination_index']-global_offset;destination=2 if passage['direction']=='A_to_B' else 1
            label_path=ids[start:stop+1];ref=np.flatnonzero((ids==1)&(np.arange(len(ids))>=stop))
            ref_destination=ref[codes[ref]==destination]
            def arrival(indices):
                if not len(indices):return None
                index=int(indices[0]);return dict(frame_index=global_offset+index,elapsed_time_ps=float(tt[index]),
                    region={0:'unassigned',1:'A',2:'B'}[int(codes[index])],observed_lag_from_destination_ps=float(tt[index]-tt[stop]))
            passage.update(origin_last_label_id=int(ids[start]),destination_first_label_id=int(ids[stop]),
                labels_observed=np.unique(label_path).tolist(),lambda_minimum=float(lambdas[label_path-1].min()),lambda_maximum=float(lambdas[label_path-1].max()),
                reference_frames_during_sampled_passage=int(np.count_nonzero(label_path==1)),
                first_subsequent_reference_observation=arrival(ref),first_subsequent_reference_destination_region_observation=arrival(ref_destination),
                reference_annotation='First saved reference observations at/after arrival within this fixed window; not proof of persistent unsaved geometry.')
    result['interpretation']+=' All labels contribute to resident paths; no continuous-reference 10ps gate is imposed.'
    return result

def reference_episodes(label_ids,region_a,region_b,times,offset):
    episodes=[]
    for r in range(14):
        mask=label_ids[r]==1;i=0
        while i<len(mask):
            if not mask[i]:i+=1;continue
            stop=i+1
            while stop<len(mask) and mask[stop]:stop+=1
            episodes.append(dict(resident_id=r+1,first_frame_index=offset+i,last_frame_index=offset+stop-1,frames=stop-i,
                first_elapsed_ps=float(times[r,i]),last_elapsed_ps=float(times[r,stop-1]),sampled_span_ps=float(times[r,stop-1]-times[r,i]),
                left_window_censored=i==0,right_window_censored=stop==len(mask),
                original_A_frames=int(region_a[r,i:stop].sum()),original_B_frames=int(region_b[r,i:stop].sum()),
                unassigned_frames=int(np.count_nonzero(~(region_a[r,i:stop]|region_b[r,i:stop])))))
            i=stop
    return dict(episodes=episodes,interpretation='Resident-specific reference-label episodes are truncated by exchanges. Their duration is descriptive and never a >=10ps feasibility requirement.')

def reduced_potentials(energies):
    """State by sample, resident-major; an additive sample gauge cancels."""
    e=np.asarray(energies,np.float64)
    require(e.ndim==3 and e.shape[0]==14 and e.shape[2]==14 and np.isfinite(e).all(),'Invalid direct-energy matrix')
    return (BETA*(e-e[...,0,None])).reshape(-1,14).T

def mbar_diagnostics(energies,label_ids,region_a,region_b):
    """Direct full-Hamiltonian vectors, shifted only by their lambda1 column."""
    e=np.asarray(energies,np.float64);origin=np.asarray(label_ids).ravel();n=origin.size
    require(e.shape==label_ids.shape+(14,) and np.isfinite(e).all(),'Invalid full14 energy vectors')
    counts=np.bincount(origin,minlength=15)[1:15];u=reduced_potentials(e)
    raw={'A':int(region_a.sum()),'B':int(region_b.sum())}
    result=dict(status='OBSERVED_SUPPORT_ENERGY_NORMALIZER_ONLY',counts_by_label=counts.tolist(),raw_region_counts=raw,
        reduced_potential_definition='beta*(U_k-U_1) from each saved DIRECT14 full-potential vector; common pV and kinetic terms cancel at common T/P.',
        thermodynamic_odds=None,regional_ratio=None,equilibrium_confidence_interval=None,
        interpretation='Numerical label overlap and observed-weight concentration only; no regional weight mass, equilibrium probability or independent-sample count.')
    if np.any(counts==0):return result|dict(status='NORMALIZER_NOT_ATTEMPTED_MISSING_LABEL',regions={k:dict(n=v,status='NO_NORMALIZER') for k,v in raw.items()})
    try:fit=solve_mbar(u,counts,tol=1e-10,maxiter=10000)
    except (ValueError,RuntimeError,FloatingPointError) as error:return result|dict(status='NORMALIZER_FAILED_NO_REGIONAL_ESTIMATE',error=repr(error),regions={k:dict(n=v,status='NO_NORMALIZER') for k,v in raw.items()})
    f=fit['f_k'];den=logsumexp(np.log(counts)[:,None]+f[:,None]-u,axis=0);logs=-den;resident=np.repeat(np.arange(1,15),label_ids.shape[1])
    def concentration(selected):
        selected=np.asarray(selected,bool).ravel();number=int(selected.sum())
        if not number:return dict(n=0,status='NOT_OBSERVED_UNSUPPORTED',effective_weight_count=None,maximum_normalized_weight=None)
        normalized=np.exp(logs[selected]-logsumexp(logs[selected],axis=0))
        by_resident=np.bincount(resident[selected],weights=normalized,minlength=15)[1:15]
        return dict(n=number,status='OBSERVED_WEIGHT_CONCENTRATION_ONLY',effective_weight_count=float(1/np.sum(normalized**2)),
            maximum_normalized_weight=float(normalized.max()),normalized_weight_concentration_by_resident=by_resident.tolist(),
            raw_samples_by_resident=np.bincount(resident[selected],minlength=15)[1:15].tolist())
    weights=fit['weights_nk'];normalized=weights/weights.sum(axis=0)
    return result|dict(f_k=f.tolist(),overlap_matrix=fit['overlap_matrix'].tolist(),overlap_eigenvalues=fit['overlap_eigenvalues'].tolist(),
        overlap_spectral_gap=fit['overlap_spectral_gap'],overlap_components={str(t):stable.graph_components(fit['overlap_matrix'],t) for t in (1e-12,1e-8)},
        effective_weight_count_by_state=fit['effective_sample_size_by_state'].tolist(),maximum_normalized_weight_by_state=normalized.max(axis=0).tolist(),
        iterations=fit['iterations'],fixed_point_residual=fit['fixed_point_residual'],maximum_weight_normalization_error=fit['maximum_weight_normalization_error'],
        target_reference_weight_concentration=concentration(np.ones(label_ids.shape,bool)),regions={name:concentration(mask) for name,mask in (('A',region_a),('B',region_b))})

def analyze_network(angles,scalars,flags,label_ids,elapsed_ps,energies,scalar_names,flag_names,angle_labels,fixed_labels):
    scalar_names=list(scalar_names);flag_names=list(flag_names);angle_names=[a['name'] for a in angle_labels]
    require(angles.shape==(14,4400,84) and scalars.shape==(14,4400,len(scalar_names)) and flags.shape==(14,4400,len(flag_names)),'Incomplete geometry arrays')
    require(label_ids.shape==elapsed_ps.shape==(14,4400) and energies.shape==(14,4400,14),'Incomplete label/time/energy arrays')
    require(all(np.isfinite(x).all() for x in (angles,scalars,elapsed_ps,energies)) and flags.dtype==np.bool_,'Nonfinite input or flag dtype')
    require(np.array_equal(elapsed_ps,np.tile(np.arange(1,4401)*.5,(14,1))),'Half-ps clock differs')
    require(np.array_equal(np.sort(label_ids,axis=0),np.tile(np.arange(1,15)[:,None],(1,4400))),'Complete label permutation required for every saved frame')
    require([x['id'] for x in fixed_labels]==list(range(1,15)) and fixed_labels[0]['lambda']==1. and all(0<x['lambda']<=1 for x in fixed_labels),'Fixed REST2 labels differ')
    require(len(set(angle_names))==84 and set(ION_NAMES)<=set(scalar_names),'Missing/duplicate descriptors')
    fidx={name:flag_names.index(name) for name in flag_names};result=dict(status='COMPLETE_ONE_NETWORK_REST2_OBSERVED_SUPPORT_NOT_EQUILIBRIUM',windows={},fixed_labels=fixed_labels,
        input_counts=dict(residents=14,all_frames=61600,preparation_frames=5600,stationary_frames=56000),thermodynamic_odds=None,regional_ratio=None,equilibrium_confidence_interval=None)
    for window,(start,stop) in WINDOWS.items():
        aa=angles[:,start:stop];ss=scalars[:,start:stop];ff=flags[:,start:stop];ll=label_ids[:,start:stop];tt=elapsed_ps[:,start:stop];ee=energies[:,start:stop]
        a=ff[:,:,fidx['original_A']];b=ff[:,:,fidx['original_B']];core=ff[:,:,fidx['core_intact']]
        require(not np.any(a&b) and np.all(core[a|b]),'Original region/core relation differs')
        flat_a=aa.reshape(-1,84);flat_s=ss.reshape(-1,len(scalar_names));flat_f=ff.reshape(-1,len(flag_names));flat_l=ll.ravel();residents=np.repeat(np.arange(1,15),stop-start)
        def summary(mask):return compact_summary(flat_a[mask],flat_s[mask],flat_f[mask],scalar_names,flag_names,angle_names)
        groups={'A':a.ravel(),'B':b.ravel(),'unassigned':(~(a|b)).ravel(),'core_intact':core.ravel(),'core_violating':(~core).ravel(),
            'donor_present':flat_f[:,fidx['donor']],'donor_absent':~flat_f[:,fidx['donor']],'G8_0to120':flat_f[:,fidx['G8_0to120']],'G8_other':~flat_f[:,fidx['G8_0to120']]}
        reference=flat_l==1;owners=np.argmax(ll==1,axis=0);columns=np.arange(stop-start)
        out=dict(slice_indices=[start,stop],stationary_time_interval_ps=[.5*(start-400),.5*(stop-400)],interval_convention='left open, right closed',n=len(flat_a),
            geometry=summary(np.ones(len(flat_a),bool)),by_region_and_contact={name:summary(mask) for name,mask in groups.items()},
            by_label={str(label):summary(flat_l==label) for label in range(1,15)},label_visits=stable.label_visits(ll,tt),
            transport=transport(a,b,core,tt,ll,fixed_labels,start),normalizer=mbar_diagnostics(ee,ll,a,b),
            packing_bins=packing_bins(flat_a,flat_s,flat_f,flat_l,scalar_names,flag_names,angle_names,residents),
            reference_observations=dict(n=int(reference.sum()),filter='ALL lambda1 observations, including immediate exchange arrivals; no settling exclusion',
                geometry=summary(reference),by_region_and_contact={name:summary(reference&mask) for name,mask in groups.items()},
                by_resident={str(r):summary(reference&(residents==r)) for r in range(1,15)},
                packing_bins=packing_bins(flat_a[reference],flat_s[reference],flat_f[reference],flat_l[reference],scalar_names,flag_names,angle_names,residents[reference]),
                chronology=dict(frame_indices=list(range(start,stop)),elapsed_time_ps=tt[0].tolist(),resident_ids=(owners+1).tolist(),
                    original_A=a[owners,columns].tolist(),original_B=b[owners,columns].tolist(),core_intact=core[owners,columns].tolist(),
                    interpretation='Reference-label ensemble series switches residents; never a molecular trajectory or dwell series.'),
                episodes=reference_episodes(ll,a,b,tt,start)))
        if window=='stationary_all':out['by_resident']={str(r+1):compact_summary(aa[r],ss[r],ff[r],scalar_names,flag_names,angle_names) for r in range(14)}
        result['windows'][window]=out
    result['regional_block_support']={region:{view:[i+1 for i in range(8) if (result['windows'][f'stationary_block_{i+1:02d}']['reference_observations'] if view=='reference' else result['windows'][f'stationary_block_{i+1:02d}'])['by_region_and_contact'][region]['n']>0] for view in ('all_labels','reference')} for region in ('A','B')}
    result['interpretation']='Separate history only. Raw resident passages, label transport and unfiltered reference observations are distinct views. No pooled populations, rates, A:B odds, regional ratios, confidence intervals or automatic convergence declaration.'
    return result
