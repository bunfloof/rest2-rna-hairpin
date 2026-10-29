"""Established native-RNA descriptors, with no Context or force evaluation."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import openmm as mm
from openmm import app

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v7_d57_wall_ablation_analysis_v1 import analyze as frozen
from stationary_packing_bias_v1 import packing

PINS={Path(frozen.__file__):'5ce7bbd07b9e1d463d4aa4bc9fc3e27d17f590da7421f08656dd0efd99c36a1a',
      Path(frozen.torsion.__file__):'0777a6e6af1a7cf2ec0537075705e4a3f586ccc006c3be9c1e72af766a89a710',
      ROOT/'hairpin_analysis/geometry.py':'586ee602f7a873d648d094860962560c04a4ae74c8a4eee4cd533a40b47aa851',
      Path(packing.__file__):'ea225adabac4cabccc305c7ffa07cdda47601cd189c3fb3788e3d35bd688955e'}
CORE=frozen.CORE
GEOMETRY_NAMES=('q_nm','d57_nm','d58_nm','DA_nm','HA_nm','DHA_deg','HN1_A3H3prime_nm',
 'C4_Psi5_centroid_nm','C4_Psi5_normal_angle_deg','C4_Psi5_plane_height_nm','C4_Psi5_offset_nm',
 'C_contact_nm')+CORE+('sugar_a_deg','sugar_b_deg','sugar_amplitude_deg','sugar_fit_rms_deg')
FLAG_NAMES=('original_A','original_B','core_intact','donor','inside_C','G8_0to120','core_unassigned')

def require(test,message):
    if not test:raise ValueError(message)

class Geometry:
    def __init__(self,topology_path,system_path,reference_positions):
        for path,digest in PINS.items():
            require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Changed geometry dependency: '+str(path))
        top=app.PDBFile(str(topology_path)).topology
        system=mm.XmlSerializer.deserialize(Path(system_path).read_text())
        self.region_A,region_B=frozen.r.boundary.candidate_regions(top)
        core=frozen.r.boundary.Region('common_core',tuple(b for b in region_B.boundaries if b.name.startswith('stem_')))
        self.built={'topology':top,'system':system,'positions_nm':np.asarray(reference_positions,np.float64),
          'definition':frozen.r.bias.from_native(top,system),'original_region':region_B,'region':core}
        self.geom,self.labels,self.quartets,self.reporter=frozen.native_geometry(self.built)
        self.groups=packing.base_groups(top)
        require(len(self.labels)==84 and system.getNumParticles()==5596,'Wrong native model')
        self.ring_indices=[next(i for i,v in enumerate(self.labels) if v['residue']==5 and v['kind']==f'nu{j}') for j in range(5)]
        self.chi8=next(i for i,v in enumerate(self.labels) if v['name']=='chi8')
        theta=4*np.pi*(np.arange(5)-2)/5
        self.cos,self.sin=np.cos(theta),np.sin(theta)

    def measure(self,xyz,box):
        g=frozen.continuous(xyz,box,self.built,self.geom,self.quartets,self.reporter)
        a=frozen.r.boundary.evaluate(self.region_A,xyz)
        nu=g['angles'][self.ring_indices]
        aa=.4*np.dot(nu,self.cos);bb=-.4*np.dot(nu,self.sin)
        fit=aa*self.cos-bb*self.sin
        values={'q_nm':g['cv']['N1_OP2_nm'],'d57_nm':g['original']['values_nm']['d57'],
          'd58_nm':g['cv']['d58_nm'],**{n:g['donor'][n] for n in ('DA_nm','HA_nm','DHA_deg')},
          'HN1_A3H3prime_nm':g['reporter_nm'],
          **{'C4_Psi5_'+k:v for k,v in g['stack'].items()},'C_contact_nm':g['C_contact_nm'],
          **{n:g['original']['values_nm'][n] for n in CORE},
          'sugar_a_deg':float(aa),'sugar_b_deg':float(bb),'sugar_amplitude_deg':float(np.hypot(aa,bb)),
          'sugar_fit_rms_deg':float(np.sqrt(np.mean((nu-fit)**2)))}
        A=bool(a['inside']);B=bool(g['original']['inside']);C=bool(g['active']['inside'])
        flags={'original_A':A,'original_B':B,'core_intact':C,
          'donor':bool(g['donor']['selected_DA035_angle135']),
          'inside_C':bool(B and g['C_contact_nm']<=.4),
          'G8_0to120':bool(0<=g['angles'][self.chi8]<=120),'core_unassigned':bool(C and not A and not B)}
        require(not(A and B),'Original A/B unexpectedly overlap')
        return {'angles':g['angles'],'values':values,'flags':flags,'core_energy':g['active']['energy_kj_mol'],
           'core_components':g['components'],'original_A_violations':a['violations'],
           'original_B_violations':g['original']['violations'],'core_violations':g['active']['violations'],
           'existing_geometry':g}
