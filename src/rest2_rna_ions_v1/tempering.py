"""Literal REST2 offsets on the fixed neutral RNA-plus-ions native System.

This module creates Systems, never Contexts. No ladder, starts, thermostat,
barostat seed, dynamics budget or execution release is selected here.
"""
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from numbers import Real
import xml.etree.ElementTree as ET
import openmm as mm
from openmm import unit as u

BASE_SHA256='fcb480d9a2c9a8d006b0657f698a7a8a0adb20f0ba2005ec64c6e4cfd1a91952'
TOPOLOGY_IDENTITY_SHA256='66d4a3cb799060e3f2784ba6604a71ccc79d5fca771e43363a8c2a7771603f99'
LAMBDA='rest_lambda_minus_one'
SQRT_LAMBDA='rest_sqrt_lambda_minus_one'
NAMES=(LAMBDA,SQRT_LAMBDA)
TORSION_EXPRESSION='rest_lambda_minus_one*k*(1+cos(n*theta-phase))'
RNA=tuple(range(382));WATER=tuple(range(382,5521));IONS=tuple(range(5521,5596));HOT=RNA+IONS

def _require(ok,message):
    if not ok:raise ValueError(message)
def _xml(value):return mm.XmlSerializer.serialize(value)
def _digest(text):return hashlib.sha256(text.encode('utf8')).hexdigest()
def _only(system,cls):
    found=[f for f in system.getForces() if isinstance(f,cls)]
    _require(len(found)==1,'Ambiguous force '+cls.__name__)
    return found[0]

def parameters(lambda_value):
    """Native global offsets for one lambda in (0,1]; no effective-T ladder."""
    _require(isinstance(lambda_value,Real) and not isinstance(lambda_value,bool),'lambda must be a real number')
    lam=float(lambda_value)
    _require(math.isfinite(lam) and 0.<lam<=1.,'lambda must be finite and in (0,1]')
    return {LAMBDA:lam-1.,SQRT_LAMBDA:math.sqrt(lam)-1.}

def asactual(context):
    """Read both globals without changing a Context or querying its energy."""
    values={name:float(context.getParameter(name)) for name in NAMES}
    _require(all(math.isfinite(v) for v in values.values()),'Nonfinite REST2 global readback')
    return values

def set_lambda(context,lambda_value):
    """Set/read back both globals while the caller holds the resident paused.

    All validation precedes writes. A failed/partial update attempts to restore
    both prior values and always raises; it never resumes or retries dynamics.
    Concurrent stepping/parameter writes are not permitted by this operation.
    """
    target=parameters(lambda_value);before=asactual(context)
    try:
        for name in NAMES:context.setParameter(name,target[name])
        actual=asactual(context)
        _require(actual==target,'REST2 two-global commit readback differs')
        return actual
    except BaseException as error:
        failures=[]
        for name in NAMES:
            try:context.setParameter(name,before[name])
            except BaseException as rollback_error:failures.append((name,repr(rollback_error)))
        try:
            if asactual(context)!=before:failures.append(('readback','original values not restored'))
        except BaseException as rollback_error:failures.append(('readback',repr(rollback_error)))
        if failures:raise RuntimeError('REST2 update failed; rollback incomplete; stop resident: '+repr(failures)) from error
        raise

def build(base,topology):
    """Return (tempered System, JSON-safe source/assignment metadata).

    Exact source admission occurs before any change. The caller may subsequently
    clone the returned System and choose its own separately reviewed barostat
    seeds. The passed base, its seed and its default box are never modified.
    """
    original=_xml(base)
    _require(_digest(original)==BASE_SHA256,'Require exact fixed common chiND source before per-resident seed edits')
    _require(base.getNumParticles()==5596 and base.getNumConstraints()==5260 and base.getNumForces()==7,'Unexpected native System size')
    atoms=list(topology.atoms())
    identity=dict(atoms=[(a.index,a.residue.index,a.residue.name,a.name,a.element.symbol) for a in atoms],
        bonds=sorted(tuple(sorted((a.index,b.index))) for a,b in topology.bonds()))
    _require(_digest(json.dumps(identity,sort_keys=True,separators=(',',':')))==TOPOLOGY_IDENTITY_SHA256,'Native atom-name/connectivity identity differs')
    _require([a.index for a in atoms]==list(range(5596)),'Atom order differs')
    _require(all(atoms[i].residue.index<12 for i in RNA),'RNA partition differs')
    _require(all(atoms[i].residue.name=='HOH' for i in WATER),'Cold partition is not exclusively water')
    _require(Counter(atoms[i].residue.name for i in IONS)==Counter(NA=43,CL=32),'Hot ion partition differs')
    _require(len({atoms[i].residue.index for i in WATER})==1713,'Unexpected water count')
    hot=set(HOT);rna=set(RNA);cold=set(WATER)
    _require(hot.isdisjoint(cold) and hot|cold==set(range(5596)),'Hot/cold partition is incomplete')
    expected_types=['HarmonicBondForce','PeriodicTorsionForce','NonbondedForce','HarmonicAngleForce','CMMotionRemover','MonteCarloBarostat','CustomCentroidBondForce']
    _require([type(f).__name__ for f in base.getForces()]==expected_types,'Unexpected native force types')
    _require([f.getForceGroup() for f in base.getForces()]==[0,0,0,0,0,0,30],'Unexpected force groups')
    for force in base.getForces():
        if hasattr(force,'getNumGlobalParameters'):_require(force.getNumGlobalParameters()==0,'Unexpected preexisting Force global parameters')
    for a,b in topology.bonds():_require((a.index in hot)==(b.index in hot),'Hot/cold covalent boundary is unsupported')
    for index in range(base.getNumConstraints()):
        a,b,_=base.getConstraintParameters(index);_require((a in hot)==(b in hot),'Hot/cold constraint boundary is unsupported')
    old_nb=_only(base,mm.NonbondedForce);old_torsion=_only(base,mm.PeriodicTorsionForce)
    _require(old_nb.getNumParticleParameterOffsets()==old_nb.getNumExceptionParameterOffsets()==0,'Preexisting nonbonded offsets')
    _require(old_torsion.getNumTorsions()==1348,'Expected all 1348 native RNA proper/improper terms')
    # Decimal sums are computed directly from the admitted serialized charges.
    original_tree=ET.fromstring(original);nb_node=next(f for f in original_tree.find('Forces') if f.get('type')=='NonbondedForce')
    decimal_q=[Decimal(p.get('q')) for p in nb_node.find('Particles')]
    charge_sums={name:sum((decimal_q[i] for i in ids),Decimal(0)) for name,ids in (('RNA',RNA),('ions',IONS),('hot',HOT),('cold',WATER))}
    _require(charge_sums==dict(RNA=Decimal('-11'),ions=Decimal('11'),hot=Decimal(0),cold=Decimal(0)),'Neutral hot/cold source partition differs')
    output=mm.XmlSerializer.deserialize(original);nb=_only(output,mm.NonbondedForce)
    nb.addGlobalParameter(LAMBDA,0.);nb.addGlobalParameter(SQRT_LAMBDA,0.)
    for index in HOT:
        q,sigma,epsilon=old_nb.getParticleParameters(index)
        nb.addParticleParameterOffset(SQRT_LAMBDA,index,q,0.,0.)
        nb.addParticleParameterOffset(LAMBDA,index,0.,0.,epsilon)
    hot_exceptions=[];cold_exceptions=[]
    for index in range(old_nb.getNumExceptions()):
        a,b,qprod,sigma,epsilon=old_nb.getExceptionParameters(index)
        _require((a in hot)==(b in hot),'Unexpected hot/cold nonbonded exception')
        if a in hot:
            nb.addExceptionParameterOffset(LAMBDA,index,qprod,0.,epsilon);hot_exceptions.append(index)
        else:cold_exceptions.append(index)
    _require(len(hot_exceptions)==2115 and len(cold_exceptions)==5139,'Unexpected exception partition')
    correction=mm.CustomTorsionForce(TORSION_EXPRESSION)
    correction.setName('REST2 RNA proper and improper torsion correction; native force retained')
    correction.setForceGroup(29);correction.setUsesPeriodicBoundaryConditions(old_torsion.usesPeriodicBoundaryConditions())
    correction.addGlobalParameter(LAMBDA,0.)
    for name in ('n','phase','k'):correction.addPerTorsionParameter(name)
    for index in range(old_torsion.getNumTorsions()):
        a,b,c,d,n,phase,k=old_torsion.getTorsionParameters(index)
        _require({a,b,c,d}<=rna,'Non-RNA or boundary torsion is unsupported')
        correction.addTorsion(a,b,c,d,[n,phase.value_in_unit(u.radian),k.value_in_unit(u.kilojoule_per_mole)])
        copied=correction.getTorsionParameters(index);ids=copied[:4];values=copied[4]
        _require(tuple(ids)==(a,b,c,d) and tuple(values)==(n,phase.value_in_unit(u.radian),k.value_in_unit(u.kilojoule_per_mole)),'Torsion copy loses precision or order')
    output.addForce(correction)
    _require(nb.getNumParticleParameterOffsets()==914 and nb.getNumExceptionParameterOffsets()==2115,'Unexpected offset counts')
    # Exact inverse serialization: remove only the added correction and the two
    # globals/offset arrays, then require the entire native System byte identity.
    inverse_tree=ET.fromstring(_xml(output));forces=inverse_tree.find('Forces');forces.remove(forces[-1])
    inverse_nb=next(f for f in forces if f.get('type')=='NonbondedForce')
    for tag in ('GlobalParameters','ParticleOffsets','ExceptionOffsets'):inverse_nb.find(tag).clear()
    restored=mm.XmlSerializer.deserialize(ET.tostring(inverse_tree,encoding='unicode'))
    _require(_xml(restored)==original,'Undo fails exact original System serialization')
    _require(_xml(base)==original,'Input base mutated')
    for index in (0,1,3,4,5,6):_require(_xml(output.getForce(index))==_xml(base.getForce(index)),'Unedited native Force changed')
    _require(all(nb.getParticleParameters(i)==old_nb.getParticleParameters(i) for i in range(5596)),'Base particle record changed')
    _require(all(nb.getExceptionParameters(i)==old_nb.getExceptionParameters(i) for i in range(7254)),'Base exception record changed')
    metadata=dict(status='BUILT_FILE_ONLY_REST2_RNA_IONS_NOT_ENGINE_VALIDATED',base_system_sha256=BASE_SHA256,
        topology_identity_sha256=TOPOLOGY_IDENTITY_SHA256,tempered_system_sha256=_digest(_xml(output)),
        hot_indices=list(HOT),RNA_indices=list(RNA),ion_indices=list(IONS),cold_water_index_range=[382,5521],
        particles=5596,hot_particles=457,cold_particles=5139,constraints=5260,water_residues=1713,ions=dict(NA=43,CL=32),
        source_charge_sums_e={key:str(value) for key,value in charge_sums.items()},
        parameters=NAMES,default_parameters=parameters(1.),parameter_equation='rest_lambda_minus_one=lambda-1; rest_sqrt_lambda_minus_one=sqrt(lambda)-1',
        particle_offsets=914,hot_exception_offsets=2115,unchanged_cold_exceptions=5139,hot_exception_indices=hot_exceptions,
        native_RNA_torsions_retained=1348,added_torsion_corrections=1348,correction_expression=TORSION_EXPRESSION,correction_force_group=29,core_force_group=30,
        correction_uses_periodic=correction.usesPeriodicBoundaryConditions(),
        scaling='Hot q=sqrt(lambda)*q0 and epsilon=lambda*epsilon0; sigma unchanged. All-hot exception charge products and epsilon scale by lambda. Original RNA proper/improper torsions plus the correction equal lambda times their native potential. Cold-only nonbonded terms, bonds, angles, constraints and common-core walls are unchanged.',
        energy_equation='U(lambda)=U_unchanged+lambda*(U_hot_hot_nonbonded+U_RNA_torsions)+sqrt(lambda)*U_hot_cold_nonbonded; U_unchanged includes cold-cold nonbonded, all harmonic bonds/angles and the common core.',
        original_force_order_preserved=True,native_nonbonded_records_preserved=True,all_other_forces_masses_constraints_default_box_barostat_seed_exact=True,
        undo_restores_exact_base_serialization=True,Context_calls=0,energy_force_queries=0,minimizations=0,MD_steps=0,
        no_ladder_or_source_allocation=True,no_execution_release=True,
        applicability='Literal model builder only. Numerical parameter-offset, exception, torsion-cancellation and lambda=1 engine checks remain separate. RNA plus all ions is neutral; no net charge normalization is introduced. Read all intended label energies directly in any later reviewed runner.')
    return output,metadata
