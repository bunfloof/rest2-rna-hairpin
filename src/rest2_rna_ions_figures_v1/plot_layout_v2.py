"""Plot the two REST2 networks from a completed analysis."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'rest2_rna_ions_v1'
MANIFEST=SOURCE/'analysis_frozen_manifest.json'
MANIFEST_SHA='08e12e391d458cc826083ce014d95911ee8817be9ff6a897291b86ebe9b96c02'
PACKAGED_MANIFEST_SHA = 'e18ad595358d14aba79fd5fe4545a95fb7364e3fe275474234ce8a16ebfd22aa'
ANALYZER_SHA='9f524f67364ca1aded8658020f19e12bf2e3a61aa53edc3b59781d99e2fbb8fe'
STATUS='COMPLETE_ALL_FRAME_REST2_RNA_IONS_ANALYSIS_NOT_EQUILIBRIUM'
COUNTS=dict(networks=2,residents=28,all_frames=123200,preparation_frames=11200,stationary_frames=112000,exchange_attempts=52000)
WINDOWS={'stationary_all':(400,4400),'stationary_first_half':(400,2400),'stationary_second_half':(2400,4400)}
WINDOWS.update({f'stationary_block_{i+1:02d}':(400+500*i,900+500*i) for i in range(8)})
COLORS=('#0072B2','#D55E00','#D9D9D9','#8E4585')
TITLES=('Network 1 · A sources','Network 2 · odd H_D / even H_L sources')
X=np.arange(11);TICKS=['All','H1','H2']+[str(i) for i in range(1,9)]

def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def categories(flags, names):
    region_a = flags[..., names.index('original_A')]
    region_b = flags[..., names.index('original_B')]
    core_intact = flags[..., names.index('core_intact')]
    require(not np.any(region_a & region_b) and np.all(core_intact[region_a | region_b]),
            'Original region/core definitions differ')
    return np.where(region_a, 0, np.where(region_b, 1, np.where(core_intact, 2, 3))).astype(np.int8)


def reference_arrays(data):
    start, stop = WINDOWS['stationary_all']
    reference = data['label_id'][:, start:] == 1
    require(np.all(reference.sum(axis=0) == 1), 'Exactly one reference sample per stationary time required')
    return reference.argmax(axis=0), np.arange(start, stop)

def load_complete(path,digest):
    path=Path(path).resolve();require(sha(path)==digest,'Complete analysis hash differs')
    report=read(path);require(report['status']==STATUS and report['counts']==COUNTS,'Both complete REST2 networks required')
    require(not (path.parent/'analysis_failure.json').exists() and not (SOURCE/'CAMPAIGN_RUNNING.lock').exists(),'Failed analysis or running capture')
    require(all(report[k] is None for k in ('thermodynamic_odds','regional_ratio','equilibrium_confidence_interval')),'Unexpected thermodynamic output')
    capture = Path(report['source_report'])
    require(sha(capture) == report['source_report_sha256'], 'Terminal capture binding differs')
    source_dir = capture.parents[1]
    require(not (source_dir / 'CAMPAIGN_RUNNING.lock').exists(), 'Capture still running')
    manifest_digest = sha(MANIFEST)
    require(manifest_digest in (MANIFEST_SHA, PACKAGED_MANIFEST_SHA), 'Frozen analysis changed')
    require(sha(source_dir / 'analyze.py') == ANALYZER_SHA, 'Frozen analyzer changed')
    frozen = read(MANIFEST)
    dependencies = report['analysis_code_sha256']
    if manifest_digest == PACKAGED_MANIFEST_SHA:
        source_root = source_dir.parent.resolve()
        expected_paths = {
            'src/' + Path(name).resolve().relative_to(source_root).as_posix(): h
            for name, h in dependencies.items()
        }
        require(len(expected_paths) == len(dependencies), 'Duplicate analysis dependency')
    else:
        expected_paths = dependencies
    require(expected_paths == frozen['primary_analysis_files_sha256'], 'Primary frozen dependency map differs')
    pins = {str(path): digest, str(MANIFEST): manifest_digest}
    for name, h in dependencies.items():
        require(sha(name) == h, 'Analysis dependency changed')
        pins[name] = h
    terminal=read(capture)
    require(terminal['status']=='COMPLETE_FIXED_TWO_NETWORK_REST2_RNA_IONS_FEASIBILITY' and terminal['frames']==123200
        and terminal['exchange_attempts']==52000 and terminal['MD_steps']==61600000,'Capture incomplete')
    require(terminal['source_and_code_sha256'][str(source_dir / 'run.py')] == report['producer_sha256'], 'Capture producer binding differs')
    pins[str(capture)]=report['source_report_sha256']
    require([v['network_id'] for v in report['networks']]==[1,2],'Network order differs')
    files=['labels.json','frame_map.json','cross_network_geometry.json']+[f'network_{n:02d}_{tail}' for n in (1,2) for tail in ('all_descriptors.npz','diagnostics.json')]
    for name in files:
        p=path.parent/name;h=sha(p);require(report['artifact_sha256'].get(str(p))==h,'Unbound figure input: '+name);pins[str(p)]=h
    labels=read(path.parent/'labels.json');schema=frozen['schema']
    require(labels['scalar_names']==schema['scalar_names'] and labels['flag_names']==schema['flag_names'],'Descriptor schema differs')
    require(len(labels['angle_labels'])==84 and len({a['name'] for a in labels['angle_labels']})==84,'Torsion schema differs')
    require(labels['phase_indices']==dict(preparation=[0,400],stationary=[400,4400]),'Phase boundary differs')
    ladder=labels['fixed_labels'];require([v['id'] for v in ladder]==list(range(1,15)) and ladder[0]['lambda']==1.,'Label order/reference differs')
    lambdas=np.array([v['lambda'] for v in ladder]);require(np.all(np.diff(lambdas)<0) and np.all(lambdas>0),'REST2 ladder differs')
    mapping=read(path.parent/'frame_map.json')
    require(len(mapping)==6160 and {(v['network_id'],v['resident_id'],v['chunk_index'],v['first_frame_index'],v['frames']) for v in mapping}
        =={(n,r,c,c*20,20) for n in (1,2) for r in range(1,15) for c in range(220)},'Incomplete all-frame mapping')
    data=[];nets=[]
    for n in (1,2):
        with np.load(path.parent/f'network_{n:02d}_all_descriptors.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
        for name,shape in [('angles_deg',(14,4400,84)),('scalars',(14,4400,len(labels['scalar_names']))),('flags',(14,4400,len(labels['flag_names']))),
            ('label_id',(14,4400)),('lambda_value',(14,4400)),('base_planarity_rms_nm',(14,4400,12))]:
            require(d[name].shape==shape and np.isfinite(d[name]).all(),'Incomplete/nonfinite descriptor: '+name)
        require(d['flags'].dtype==np.bool_ and d['label_id'].dtype.kind in 'iu','Incorrect flag/label dtype')
        require(np.array_equal(np.sort(d['label_id'],axis=0),np.tile(np.arange(1,15)[:,None],(1,4400))),'Label permutation differs')
        require(np.array_equal(d['elapsed_time_ps'],np.tile(np.arange(1,4401)*.5,(14,1))),'Half-ps clock differs')
        require(np.array_equal(d['phase_code'],np.tile(np.r_[np.ones(400),np.full(4000,2)],(14,1))),'Phase arrays differ')
        require(np.array_equal(d['lambda_value'][:,400:],lambdas[d['label_id'][:,400:]-1]),'Actual stationary lambdas differ')
        categories(d['flags'],labels['flag_names']);owner,frames=reference_arrays(d)
        p=path.parent/f'network_{n:02d}_diagnostics.json';require(Path(report['networks'][n-1]['path'])==p,'Network diagnostic mapping differs')
        net=read(p);require(net['network_id']==n and net['input_counts']==dict(residents=14,all_frames=61600,preparation_frames=5600,stationary_frames=56000),'Network cohort incomplete')
        for key,(start,stop) in WINDOWS.items():
            w=net['windows'][key];ref=w['reference_observations']
            require(w['slice_indices']==[start,stop] and w['n']==14*(stop-start) and ref['n']==stop-start,'Fixed window/reference count differs')
            require(all(w['normalizer'][k] is None for k in ('thermodynamic_odds','regional_ratio','equilibrium_confidence_interval')),'Unexpected odds/ratio/CI')
            for view in (w,ref):require(view['packing_bins']['count_sum']==view['n'] and sum(b['n'] for b in view['packing_bins']['occupied_bins'])==view['n'],'Packing bins omit samples')
        ref=net['windows']['stationary_all']['reference_observations']['chronology']
        require(ref['frame_indices']==frames.tolist() and ref['resident_ids']==(owner+1).tolist(),'Reference owner/time mapping differs')
        for k in ('original_A','original_B','core_intact'):require(ref[k]==d['flags'][owner,frames,labels['flag_names'].index(k)].tolist(),'Reference classification differs')
        data.append(d);nets.append(net)
    return labels,data,nets,pins

def figure_data(labels,data,nets,output):
    payload={'fixed_labels':labels['fixed_labels'],'windows':{k:list(v) for k,v in WINDOWS.items()},'networks':[],
        'reference_definition':'All stationary lambda1 observations; immediate arrivals retained; owner may change, never a molecular dwell/path series.',
        'weight_definition':'MBAR target-reference regional concentration uses all-label direct energies; no regional weight mass or A:B ratio.',
        'viewing_note':'SVG retains native columns; PNG/raster display can obscure brief visits. Counts and bound source arrays remain authoritative.',
        'self_image':'The separate periodic RNA self-image supplement is not part of these primary-data figures.'}
    refs=[];owners=[];codes=[]
    for n,(d,net) in enumerate(zip(data,nets),1):
        owner,frames=reference_arrays(d);owners.append(owner+1);refs.append(d['scalars'][owner,frames]);codes.append(categories(d['flags'],labels['flag_names']))
        windows={}
        for key in WINDOWS:
            w=net['windows'][key];ref=w['reference_observations']
            windows[key]={'reference':{k:ref[k] for k in ('n','geometry','by_region_and_contact','by_resident')},
                'normalizer':w['normalizer'],'by_label':w['by_label'],'all_label_geometry':w['geometry']}
        full=net['windows']['stationary_all']
        payload['networks'].append({'network_id':n,'windows':windows,'all_label_transport':full['transport'],'label_visits':full['label_visits'],
            'all_label_packing_bins':full['packing_bins'],'reference_packing_bins':full['reference_observations']['packing_bins'],
            'reference_episodes':full['reference_observations']['episodes'],'regional_block_support':net['regional_block_support']})
    write(output/'figure_data.json',payload)
    np.savez_compressed(output/'chronology_reference_data.npz',region_code=np.asarray(codes),label_id=np.asarray([d['label_id'] for d in data]),
        actual_lambda=np.asarray([d['lambda_value'] for d in data]),phase_code=np.asarray([d['phase_code'] for d in data]),
        elapsed_time_ps=np.asarray([d['elapsed_time_ps'] for d in data]),reference_owner_id=np.asarray(owners),reference_scalars=np.asarray(refs),
        reference_angles_deg=np.asarray([d['angles_deg'][o-1,np.arange(400,4400)] for d,o in zip(data,owners)]))
    return payload,codes,owners

def verify_native_svg(path):
    dims=[]
    for element in ET.parse(path).getroot().findall('.//{http://www.w3.org/2000/svg}image'):
        href=element.get('{http://www.w3.org/1999/xlink}href',element.get('href',''))
        require(href.startswith('data:image/png;base64,'),'Native chronology image not embedded')
        blob=base64.b64decode(href.split(',',1)[1]);require(blob[:8]==b'\x89PNG\r\n\x1a\n' and blob[12:16]==b'IHDR','Invalid embedded PNG')
        dims.append(list(struct.unpack('>II',blob[16:24])))
    require(sorted(dims)==sorted([[4400,14]]*4+[[4000,1]]*4),'Native chronology resampled or missing a map/strip')
    return dims

def render(labels,data,nets,output):
    sys.path.insert(0,str(ROOT/'analysis_packages'));os.environ['MPLCONFIGDIR']=str(HERE/'.matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm,Normalize,LogNorm
    from matplotlib.patches import Patch,Rectangle
    from matplotlib.collections import PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'savefig.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False,'svg.image_inline':True,'svg.fonttype':'none'})
    output.mkdir(exist_ok=False)
    _, codes, owners = figure_data(labels, data, nets, output)
    palette=plt.get_cmap('tab20')(np.linspace(0,1,14));artifacts=[];native=None
    categories_cmap=ListedColormap(COLORS);category_norm=BoundaryNorm(np.arange(-.5,4.5),4)
    lambda_min=min(v['lambda'] for v in labels['fixed_labels'])
    def save(fig, name, svg=False):
        nonlocal native
        for suffix, dpi in [('.png', 200), ('_preview.png', 105)]:
            path = output / (name + suffix)
            fig.savefig(path, dpi=dpi)
            artifacts.append(path.name)
        if svg:
            path = output / (name + '.svg')
            fig.savefig(path)
            native = verify_native_svg(path)
            artifacts.append(path.name)
        plt.close(fig)
    def windows_ax(ax,ylabel):
        ax.set_xticks(X,TICKS);ax.set_xlim(-.5,10.5);ax.axvline(2.5,color='#777777',linestyle=':',linewidth=.8)
        ax.set_xlabel('Summary window | fixed 250 ps block');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.18)
    def series(ax,y,color,marker='o',label=None):
        yy=np.array([np.nan if v is None else v for v in y],float)
        ax.plot(X[:3],yy[:3],linestyle='none',marker=marker,markersize=4,color=color,label=label)
        ax.plot(X[3:],yy[3:],marker=marker,markersize=4,linewidth=1,color=color)
    def layout(rows,title,height):
        fig,axes=plt.subplots(rows,2,figsize=(16,height),squeeze=False)
        fig.subplots_adjust(left=.085,right=.96,top=.905,bottom=.15,wspace=.24,hspace=.51)
        fig.suptitle(title,y=.976,fontsize=15)
        for n in range(2):axes[0,n].set_title(TITLES[n],pad=10)
        return fig,axes
    def label_legend(fig,y=.043):
        fig.legend(handles=[Line2D([],[],color=palette[i],label=str(i+1)) for i in range(14)],title='Hamiltonian label ID (1 = reference)',
            ncol=14,loc='lower center',bbox_to_anchor=(.52,y),frameon=False,handlelength=1.1,columnspacing=.9)

    fig,axes=plt.subplots(4,2,figsize=(16,13),gridspec_kw={'height_ratios':[3,3,.6,.6]})
    fig.subplots_adjust(left=.08,right=.93,top=.87,bottom=.16,wspace=.2,hspace=.77)
    fig.suptitle('REST2 resident paths and separate reference observations',y=.98,fontsize=16)
    fig.text(.5,.947,'All labels contribute to resident paths · every stationary λ1 arrival is retained in the lower strips',ha='center')
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS,('Original A','Original B','Core-intact unassigned','Core violation'))],
        ncol=4,loc='upper center',bbox_to_anchor=(.5,.933),frameon=False)
    for n,d in enumerate(data):
        axes[0,n].set_title(TITLES[n],pad=10)
        for row,values in enumerate((codes[n],d['lambda_value'])):
            ax=axes[row,n];ax.imshow(values,origin='lower',aspect='auto',interpolation='none',extent=(0,2200,.5,14.5),
                cmap=categories_cmap if row==0 else 'viridis',norm=category_norm if row==0 else Normalize(lambda_min,1))
            ax.axvspan(0,200,facecolor='none',edgecolor='#333333',hatch='////',linewidth=.6);ax.axvline(200,color='black',linestyle='--',linewidth=.8)
            ax.set_yticks(range(1,15));ax.set_ylabel('Resident ID · '+('structure' if row==0 else 'actual λ'))
        frames=np.arange(400,4400);owner=np.asarray(owners[n])-1
        axes[2,n].imshow(codes[n][owner,frames][None,:],origin='lower',aspect='auto',interpolation='none',extent=(200,2200,0,1),cmap=categories_cmap,norm=category_norm)
        axes[3,n].imshow((owner+1)[None,:],origin='lower',aspect='auto',interpolation='none',extent=(200,2200,0,1),cmap=ListedColormap(palette),norm=BoundaryNorm(np.arange(.5,15.5),14))
        for row,text in ((2,'λ1 regions'),(3,'λ1 owner')):axes[row,n].set_yticks([]);axes[row,n].set_ylabel(text)
        for ax in axes[:,n]:ax.set_xlim(0,2200);ax.set_xticks([0,200,600,1000,1400,1800,2200]);ax.set_xlabel('Elapsed time (ps); preparation 0–200')
        tr=nets[n]['windows']['stationary_all']['transport'];pc=tr['passage_counts']
        dwell={r:sum(v['qualifying_sampled_dwells'][r] for v in tr['residents']) for r in ('A','B')}
        fig.text(.29 if n==0 else .76,.111,f"All-label raw A→B / B→A: {pc['A_to_B']} / {pc['B_to_A']} · sampled ≥10 ps A/B runs: {dwell['A']} / {dwell['B']}",ha='center',fontsize=9)
    pos=axes[1,1].get_position();cax=fig.add_axes([.95,pos.y0,.012,pos.height])
    bar=fig.colorbar(ScalarMappable(norm=Normalize(lambda_min,1),cmap='viridis'),cax=cax);bar.set_label('Actual λ')
    if bar.solids is not None:
        bar.solids.set_rasterized(False) # Only the eight chronology strips belong in the SVG image count.
    fig.legend(handles=[Patch(facecolor=palette[i],label=str(i+1)) for i in range(14)],title='Reference observation owner (resident ID)',ncol=14,loc='lower center',bbox_to_anchor=(.5,.045),frameon=False,handlelength=1,columnspacing=.9)
    fig.text(.5,.018,'Reference strips switch residents: no molecular path or dwell inference. Label motion is descriptive.\nNative SVG retains all columns; raster viewing can obscure brief visits. Counts and source arrays are authoritative.',ha='center',fontsize=10)
    save(fig,'01_resident_and_reference_chronology',True)

    bins=[net['windows']['stationary_all']['reference_observations']['packing_bins']['occupied_bins'] for net in nets]
    allbins=bins[0]+bins[1];sets=[{b['bin_key'] for b in bs} for bs in bins];coords=np.array([b['bin_indices'] for b in allbins])
    lo=coords.min(axis=0)/10.-.03;hi=(coords.max(axis=0)+1)/10.+.03
    rows=[('count','λ1 observed frames per bin','viridis',LogNorm(1,max(2,max(b['n'] for b in allbins)))),
        ('sugar_a_deg','Mean Ψ5 sugar a (°)','coolwarm',None),('sugar_b_deg','Mean Ψ5 sugar b (°)','coolwarm',None),
        ('chi8','Circular mean G8 χ (°)','twilight',Normalize(-180,180)),('C4_Psi5_normal_angle_deg','Mean C4–Ψ5 plane angle (°)','viridis',Normalize(0,90)),
        ('donor','Observed donor fraction within bin','viridis',Normalize(0,1))]
    for i in (1,2):
        key,title,cmap,_=rows[i];limit=max(1.,max(abs(b['geometry']['scalars'][key]['mean']) for b in allbins));rows[i]=(key,title,cmap,Normalize(-limit,limit))
    fig,axes=plt.subplots(6,2,figsize=(14,22));fig.subplots_adjust(left=.08,right=.88,top=.9,bottom=.07,wspace=.22,hspace=.49)
    fig.suptitle('Unfiltered λ1 packing support and hidden geometry',y=.976,fontsize=15)
    fig.text(.5,.948,'4,000 reference observations per network · fixed 0.10 nm bins · all occupied tails retained',ha='center')
    fig.text(.5,.931,'Black outlines: network-exclusive bins. Counts and donor fractions are observed descriptors, not inferred populations.',ha='center',fontsize=10)
    for row,(key,title,cmapname,norm) in enumerate(rows):
        cmap=plt.get_cmap(cmapname)
        for n in range(2):
            patches = []
            face_colors = []
            edge_colors = []
            line_widths = []
            for b in bins[n]:
                i, j = b['bin_indices']
                patches.append(Rectangle((i / 10, j / 10), .1, .1))
                alpha = 1.
                if key == 'count':
                    value = b['n']
                elif key == 'donor':
                    value = b['geometry']['flag_counts']['donor'] / b['n']
                elif key == 'chi8':
                    chi = b['geometry']['angles']['chi8']
                    value = chi['mean_direction_deg']
                    alpha = chi['resultant_length']
                else:
                    value = b['geometry']['scalars'][key]['mean']
                color = np.array(cmap(norm(value if value is not None else 0)))
                color[3] = alpha if value is not None else 0.
                face_colors.append(color)
                if b['bin_key'] not in sets[1 - n]:
                    edge, width = 'black', .65
                elif key == 'chi8':
                    edge, width = '#BBBBBB', .25
                else:
                    edge, width = 'none', 0
                edge_colors.append(edge)
                line_widths.append(width)
            ax = axes[row, n]
            ax.add_collection(PatchCollection(patches, facecolors=face_colors, edgecolors=edge_colors, linewidths=line_widths))
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel('d57 (nm)');ax.set_ylabel('d58 (nm)');ax.set_title((TITLES[n]+'\n' if row==0 else '')+title)
        pos=axes[row,1].get_position();cax=fig.add_axes([.91,pos.y0,.014,pos.height]);fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    fig.text(.5,.031,'χ opacity is circular resultant; outlines preserve occupied support even for undefined direction.\na/b use all five ring torsions and do not assign a unique pucker. Coarse bins and means can hide geometry differences.\nFull ring, source parity, amplitude/residual and ion/planarity summaries remain in figure_data.json.',ha='center',fontsize=10)
    save(fig,'02_reference_hidden_geometry')

    fig,axes=layout(4,'Reference A/B support and resident contributions',14.5)
    for n,net in enumerate(nets):
        ww=[net['windows'][k] for k in WINDOWS];full=ww[0];ref=full['reference_observations']
        for region,color,shift in zip(('A','B'),COLORS[:2],(-.18,.18)):
            series(axes[0,n],[w['reference_observations']['by_region_and_contact'][region]['n'] for w in ww],color,label=region)
            counts=[ref['by_resident'][str(r)].get('flag_counts',{}).get('original_'+region,0) for r in range(1,15)]
            axes[1,n].bar(np.arange(1,15)+shift,counts,width=.34,color=color,label=region)
            reg=[w['normalizer']['regions'][region] for w in ww]
            series(axes[2,n],[v.get('effective_weight_count') for v in reg],color)
            absent=[i for i,v in enumerate(reg) if v['n']==0];axes[2,n].scatter(absent,[.6 if region=='A' else .45]*len(absent),marker='x',color=color)
            weights=full['normalizer']['regions'][region].get('normalized_weight_concentration_by_resident')
            if weights is not None:axes[3,n].bar(np.arange(1,15)+shift,weights,width=.34,color=color)
            else:axes[3,n].text(.02,.94 if region=='A' else .83,region+' unsupported',transform=axes[3,n].transAxes,color=color,va='top')
        windows_ax(axes[0,n],'Raw λ1 A/B observations');axes[0,n].set_yscale('symlog',linthresh=1);axes[0,n].set_ylim(bottom=0)
        axes[0,n].set_ylim(top=axes[0,n].get_ylim()[1]*1.3)
        windows_ax(axes[2,n],'All-label MBAR regional\neffective-weight count');axes[2,n].set_yscale('log');axes[2,n].set_ylim(.3,100000)
        for row,ylabel in ((1,'Raw λ1 A/B observations'),(3,'All-label MBAR normalized\nregional weight by resident')):
            axes[row,n].set_xticks(range(1,15));axes[row,n].set_xlabel('Continuous resident ID');axes[row,n].set_ylabel(ylabel)
        axes[3,n].set_ylim(0,1)
    fig.legend(handles=[Line2D([],[],color=c,marker='o',label='Original '+r) for r,c in zip(('A','B'),COLORS[:2])],
        ncol=2,loc='upper center',bbox_to_anchor=(.5,.954),frameon=False)
    fig.text(.5,.04,'Rows 1–2: all unfiltered λ1 observations. Rows 3–4: target-reference concentration from ALL labels and direct energies.\nColored × below 1 means the region was unobserved. Missing fits have no weight estimate. Kish counts are not independent samples.\nResident contributions normalize within each observed region; no regional mass, A:B odds, ratio or CI is plotted.',ha='center',fontsize=10)
    save(fig,'03_reference_support_contributions')

    fig,axes=layout(3,'Direct-energy normalizers and numerical weight support',11.5)
    gaps=[net['windows'][k]['normalizer'].get('overlap_spectral_gap') for net in nets for k in WINDOWS]
    positives=[v for v in gaps if v is not None and v>0];floor=min(1e-9,min(positives)/3) if positives else 1e-9
    for n,net in enumerate(nets):
        mm=[net['windows'][k]['normalizer'] for k in WINDOWS]
        for label in range(14):
            series(axes[0,n],[m.get('f_k',[None]*14)[label] for m in mm],palette[label])
            series(axes[2,n],[m.get('maximum_normalized_weight_by_state',[None]*14)[label] for m in mm],palette[label])
        series(axes[1,n],[m.get('overlap_spectral_gap') if m.get('overlap_spectral_gap',0)>0 else None for m in mm],'#333333')
        zeros=[i for i,m in enumerate(mm) if m.get('overlap_spectral_gap',1)<=0];axes[1,n].scatter(zeros,[floor]*len(zeros),marker='v',color='black')
        for row,title in enumerate(('Normalizer fₖ (f₁ = 0)','Overlap spectral gap','Maximum normalized state weight')):
            windows_ax(axes[row,n],title)
            missing=[i for i,m in enumerate(mm) if 'f_k' not in m];axes[row,n].plot(missing,[.03]*len(missing),transform=axes[row,n].get_xaxis_transform(),linestyle='none',marker='x',color='#B22222')
        axes[1,n].set_yscale('log');axes[1,n].set_ylim(floor/2,1.2);axes[2,n].set_yscale('log');axes[2,n].set_ylim(1/112000,1.2)
    limits=[a.get_ylim() for a in axes[0]]
    for ax in axes[0]:ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    label_legend(fig,.035)
    fig.text(.5,.012,'Red ×: unavailable fit. Downward marker: nonpositive gap at display floor. Numerical connectivity and label traffic do not establish structural mixing.',ha='center',fontsize=10)
    save(fig,'04_numerical_support')

    fig,axes=layout(4,'Base planarity and ion geometry across labels and reference windows',15)
    fig.subplots_adjust(right=.92)
    planarity=np.asarray([[[net['windows']['stationary_all']['by_label'][str(k)]['base_planarity'][f'base_{r:02d}_planarity_rms_nm']['mean'] for k in range(1,15)] for r in range(1,13)] for net in nets])
    limit=max(1e-12,float(planarity.max()))
    for n,net in enumerate(nets):
        axes[0,n].imshow(planarity[n],origin='lower',aspect='auto',extent=(.5,14.5,.5,12.5),interpolation='none',cmap='viridis',vmin=0,vmax=limit)
        axes[0,n].add_patch(Rectangle((.5,.5),1,12,fill=False,color='black',linewidth=1));axes[0,n].set_xticks(range(1,15));axes[0,n].set_yticks(range(1,13));axes[0,n].set_xlabel('Hamiltonian label (boxed 1 = reference)');axes[0,n].set_ylabel('Base residue · mean RMS (nm)')
        ww=[net['windows'][k]['reference_observations']['geometry'] for k in WINDOWS]
        stats=[w['base_planarity']['maximum_base_planarity_rms_nm'] for w in ww]
        for j,color,marker,name in ((0,'#888888','v','5th percentile'),(1,COLORS[0],'o','Median'),(2,'#555555','^','95th percentile')):
            series(axes[1,n],[s['percentiles5_50_95'][j] for s in stats],color,marker,label=name)
        series(axes[1,n],[s['maximum'] for s in stats],COLORS[1],'x',label='Maximum')
        windows_ax(axes[1,n],'λ1 maximum-base\nplanarity RMS (nm)');axes[1,n].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,fontsize=8)
        for species,color in zip(('Na','Cl'),COLORS[:2]):
            y=[net['windows']['stationary_all']['by_label'][str(k)]['ion_geometry'][species+'_within_0_4nm_RNA_count']['mean'] for k in range(1,15)]
            axes[2,n].plot(range(1,15),y,marker='o',color=color,label=species)
        axes[2,n].set_xticks(range(1,15));axes[2,n].set_xlabel('Hamiltonian label (1 = reference)');axes[2,n].set_ylabel('Observed mean ions\nwithin 0.4 nm of RNA');axes[2,n].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
        for key,color,name in [('nearest_Na_RNA_heavy_nm',COLORS[0],'Na–RNA'),('nearest_Cl_RNA_heavy_nm',COLORS[1],'Cl–RNA'),('minimum_Na_Cl_nm','#555555','Na–Cl')]:
            series(axes[3,n],[w['ion_geometry'][key]['mean'] for w in ww],color,label=name)
        windows_ax(axes[3,n],'λ1 mean nearest distance (nm)');axes[3,n].legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False)
    pos=axes[0,1].get_position();cax=fig.add_axes([.935,pos.y0,.01,pos.height]);fig.colorbar(ScalarMappable(norm=Normalize(0,limit),cmap='viridis'),cax=cax)
    fig.text(.5,.035,'Planarity quantiles describe observed spread, not uncertainty intervals. No planarity threshold or frame exclusion.\nAuxiliary labels alter ion interactions; their geometry is not physical salt thermodynamics. Ion pair certificates do not certify RNA self-images or PME finite-size independence.',ha='center',fontsize=10)
    save(fig,'05_planarity_ions')
    write(output/'figure_manifest.json',{'status':'COMPLETE_BOUND_REST2_FIGURES_VISUAL_QA_PENDING','counts':COUNTS,'reference_observations_per_network':4000,
        'files':artifacts,'native_chronology_embedded_dimensions':native,'reference_series_is_molecular_path':False,
        'no_frame_selection':True,'no_bin_selection':True,'no_smoothing':True,'no_new_estimator':True,'visual_QA':'Required after actual rendering; no prospective render was performed.'})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path)
    parser.add_argument('--analysis-sha256')
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    if not any((args.analysis,args.analysis_sha256,args.output)):
        print(json.dumps({'status':'PREPARED_FILE_ONLY_NO_OUTCOMES_READ','rendering':'Requires complete bound analysis; initial visual QA pending.'}));return
    require(args.analysis is not None and args.analysis_sha256 and args.output is not None,'Complete analysis/hash and fresh output required')
    output=args.output.resolve();require(output.parent==HERE and not output.exists(),'Fresh output inside this package required')
    labels,data,nets,pins=load_complete(args.analysis,args.analysis_sha256)
    pins.update({str(Path(__file__)):sha(__file__),str(HERE/'PLAN.txt'):sha(HERE/'PLAN.txt')})
    try:
        render(labels,data,nets,output)
        require(all(sha(p)==h for p,h in pins.items()),'Figure input changed during rendering')
        write(output/'provenance.json',{'status':'COMPLETE_BOUND_REST2_FIGURES_VISUAL_QA_PENDING','input_sha256':pins,'counts':COUNTS,
            'artifact_sha256':{str(p):sha(p) for p in output.iterdir() if p.is_file()},'scope':'Separate histories, all resident frames and all unfiltered stationary reference observations. No engine/MD or new scientific fit.'})
        print(json.dumps({'output':str(output),'provenance_sha256':sha(output/'provenance.json')}))
    except BaseException as error:
        if output.exists():write(output/'figure_failure.json',{'status':'INCOMPLETE_FIGURES_PRESERVED','error':repr(error)})
        raise

if __name__=='__main__':main()
