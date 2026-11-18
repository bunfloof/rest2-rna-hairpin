"""Neutral RNA-plus-ion REST2 access test; default preparation creates no Context."""
from datetime import datetime, timezone
from dataclasses import asdict
from fractions import Fraction
import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import traceback
import weakref

import numpy as np
import openmm as mm
from openmm import app, unit

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
from rest2_rna_ions_v1 import tempering
from stationary_AB_sources_v1 import manifest as source_manifest
from resident_packing_engine_check_v1 import run as engine
from stationary_AB_packing_v2 import atomic_replace
from stationary_packing_bias_v1 import packing
from substate_methods import boundary
from hairpin_analysis.geometry import HairpinGeometry, minimum_image

require, sha, new, encoded = engine.require, engine.sha, engine.new, engine.encoded
clone, xml, save_arrays = engine.clone, engine.xml, engine.save_arrays
PLAN = HERE / 'PLAN.txt'
MODEL = R / 'stationary_AB_sources_v1/prepared_v2/manifest.json'
SYSTEM = MODEL.parent / 'models/chiND_transfer/system.xml'
PREPARED, LOCK, ATTEMPT = (HERE / n for n in ('prepared.json', 'CAMPAIGN_RUNNING.lock', 'ATTEMPT.json'))
N, PREP_STEPS, FINAL_STEPS, SAMPLE_STEPS, CHUNK_SAMPLES, CYCLES = 14, 200000, 2200000, 500, 20, 2000
DT, T, R_KJ = .001, 310.15, .00831446261815324
BETA = 1 / (R_KJ * T)
SEED_BASE = 20290000
EDGES = [(i, i + 1) for i in range(1, 14, 2)] + [(i, i + 1) for i in range(2, 14, 2)]
ESTIMATED_OUTPUT_BYTES, MINIMUM_FREE_BYTES = 6 * 2**30, 14 * 2**30
PASS = 'COMPLETE_FIXED_TWO_NETWORK_REST2_RNA_IONS_FEASIBILITY'
PINS = {
    PLAN: '252619f0496a97250cc57b8ed65980c298e90f8f22dd040367e5d420fa65c4cf',
    Path(source_manifest.__file__): '691382067a0f4f38436b55a77d2888748d3dc95fccbd7702095c5bfb3ea008b4',
    SYSTEM: 'fcb480d9a2c9a8d006b0657f698a7a8a0adb20f0ba2005ec64c6e4cfd1a91952',
    Path(tempering.__file__): '0653d3e45e203c4b39fe9a9542c6907aaaf72dec33856cfd3ec4699824a6d480',
    Path(atomic_replace.__file__): '5c498ccd047927863520df0c4f5994eacab612a982cc4d02ac8447bbf03ec800',
    Path(engine.__file__): '76d9a5afbd9d64222c382c29f1f7a2298cd88ad8769ec7d6ba14ab87f7ffb8a7',
    Path(packing.__file__): 'ea225adabac4cabccc305c7ffa07cdda47601cd189c3fb3788e3d35bd688955e',
    Path(boundary.__file__): '828b04b13c83ae51497ff8baa4161e21fbe25516b39f53a9dae8b0ea8049fc06',
    R / 'hairpin_analysis/geometry.py': '586ee602f7a873d648d094860962560c04a4ae74c8a4eee4cd533a40b47aa851',
    engine.REFERENCE_METADATA: 'c375ef2dae69f4182c5a4446d0f175982398f967ff7c8da711cf5fa16f6be36f',
}


def atomic(path, data):
    atomic_replace.atomic_bytes(path, encoded(data))


def append(path, data):
    payload = (json.dumps(data, sort_keys=True, allow_nan=False) + '\n').encode()
    with Path(path).open('ab') as stream:
        stream.write(payload)


def all_locks():
    return sorted(set(engine.all_locks()) | {p for p in R.rglob('*_EXECUTION.lock') if p.is_file()})


def safe_failure(value):
    if isinstance(value, dict):
        return {k: safe_failure(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_failure(v) for v in value]
    return repr(value) if isinstance(value, float) and not math.isfinite(value) else value


def labels():
    return [{'id': i + 1, 'effective_temperature_K': T * (600 / T)**(i / 13),
             'lambda': (T / 600)**(i / 13)} for i in range(N)]


def seed_spec(network, resident):
    require(network in (1, 2) and 1 <= resident <= N, 'Invalid seed index')
    base = SEED_BASE + 1000 * network + 10 * resident
    return dict(barostat=base + 1, integrator=base + 2, velocity=base + 3)


def preparation_lambda(start_step, target):
    require(type(start_step) is int and 0 <= start_step < PREP_STEPS and start_step % SAMPLE_STEPS == 0,
            'Invalid preparation interval')
    tempering.parameters(target)
    t = start_step * DT
    return 1. if t < 20. else 1. + (target - 1.) * (t - 20.) / 80. if t < 100. else target


def interval_spec(network, resident, start_step, label_id, completed_sweeps, label_records):
    require(type(start_step) is int and 0 <= start_step < FINAL_STEPS and start_step % SAMPLE_STEPS == 0,
            'Invalid interval cursor')
    require(1 <= label_id <= N, 'Invalid propagation label')
    fixed = start_step >= PREP_STEPS
    target = label_records[label_id - 1]['lambda']
    lam = target if fixed else preparation_lambda(start_step, target)
    return dict(network_id=network, resident_id=resident, start_step=start_step, end_step=start_step + SAMPLE_STEPS,
                elapsed_time_ps=(start_step + SAMPLE_STEPS) * DT,
                stationary_time_ps=(start_step + SAMPLE_STEPS - PREP_STEPS) * DT if fixed else None,
                phase='stationary' if fixed else 'preparation', phase_code=2 if fixed else 1,
                label_id=label_id, lambda_value=lam, parameters=tempering.parameters(lam),
                completed_sweeps_before_interval=completed_sweeps, parameter_application_time_ps=start_step * DT,
                label_semantics='Propagation label before any endpoint sweep; preparation lambda can differ from fixed label')


def prepare():
    """Deserialize/build Systems and source arrays only; never select a platform."""
    pins = {str(Path(__file__).resolve()): sha(__file__), str(PLAN): sha(PLAN)}
    for path, expected in PINS.items():
        require(sha(path) == expected, 'Changed pinned input: ' + str(path))
        pins[str(path)] = expected
    model, pins[str(MODEL)] = source_manifest.load_manifest(MODEL)
    require(model['status'] == 'PREPARED_CONTEXT_FREE_COMMON_AB_SOURCES_NOT_INITIALIZED_OR_EQUILIBRATED',
            'Unexpected common source package')
    top_path = MODEL.parent / 'topology.pdb'
    sources = {}
    for source in model['sources']:
        name, path = source['id'], Path(source['coordinates_archive'])
        for p in [path, top_path] + ([path.with_name('box_nm.npy')] if name == 'A' else []):
            h = model['artifact_sha256'][str(p)]
            require(sha(p) == h, 'Changed packaged source: ' + str(p))
            pins[str(p)] = h
        if name == 'A':
            xyz = np.load(path, allow_pickle=False)
            box = np.load(path.with_name('box_nm.npy'), allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as data:
                xyz, box = data['xyz_nm'].copy(), data['box_nm'].copy()
        require(xyz.shape == (5596, 3) and box.shape == (3, 3) and xyz.dtype == box.dtype == np.float64
                and np.isfinite(xyz).all() and np.isfinite(box).all(), 'Invalid packaged coordinates/box')
        sources[name] = dict(xyz_nm=xyz, box_nm=box, source=source)
    require(set(sources) == {'A', 'H_D', 'H_L'}, 'Source alternatives changed')
    top = app.PDBFile(str(top_path)).topology
    base = mm.XmlSerializer.deserialize(SYSTEM.read_text())
    family, family_metadata = tempering.build(base, top)
    groups = packing.base_groups(top)
    A, B = boundary.candidate_regions(top)
    core = boundary.Region('common_paired_core', tuple(t for t in B.boundaries if t.name.startswith('stem_')))
    require(xml(base.getForce(6)) == xml(boundary.make_force(core, 5596, set(range(5596)), periodic=False, force_group=30)),
            'Common core changed')
    systems, specs = {}, []
    for network in (1, 2):
        for resident in range(1, N + 1):
            seeds = seed_spec(network, resident)
            system = clone(family)
            bar = next(f for f in system.getForces() if isinstance(f, mm.MonteCarloBarostat))
            old_seed = bar.getRandomNumberSeed()
            bar.setRandomNumberSeed(seeds['barostat'])
            require(bar.getFrequency() == 25 and bar.getDefaultTemperature().value_in_unit(unit.kelvin) == T
                    and bar.getDefaultPressure().value_in_unit(unit.bar) == 1., 'Changed NPT settings')
            restored = clone(system)
            next(f for f in restored.getForces() if isinstance(f, mm.MonteCarloBarostat)).setRandomNumberSeed(old_seed)
            require(xml(restored) == xml(family), 'Unexpected resident System edit')
            systems[network, resident] = system
            specs.append(dict(network_id=network, resident_id=resident, initial_label_id=resident,
                              source_id='A' if network == 1 else 'H_D' if resident % 2 else 'H_L', seeds=seeds,
                              system_sha256=hashlib.sha256(xml(system).encode()).hexdigest()))
    summary = dict(status='PREPARED_ONLY_REST2_RNA_IONS_ZERO_CONTEXTS', labels=labels(), edges=EDGES,
                   residents=specs, family_metadata=family_metadata,
                   dynamic_system_sha256=hashlib.sha256(xml(family).encode()).hexdigest(),
                   runtime_versions=dict(python=sys.version, numpy=np.__version__, openmm=mm.version.full_version,
                                         exchange_bit_generator='PCG64'),
                   expected_counts=dict(networks=2, residents_per_network=N, frames_per_resident=4400,
                       preparation_frames_per_resident=400, stationary_frames_per_resident=4000,
                       total_frames=123200, total_exchange_attempts=52000, aggregate_MD_steps=61600000, aggregate_ps=61600),
                   exchange_rng_seeds={str(n): SEED_BASE + 1000 * n + 999 for n in (1, 2)}, beta_mol_kJ=BETA,
                   source_and_code_sha256=pins, analysis_regions={k: asdict(v) for k, v in [('A', A), ('B', B), ('core', core)]},
                   capture=dict(rna_indices=list(tempering.RNA), ion_indices=list(tempering.IONS),
                       fixed_energy_vector_label_order=list(range(1, N + 1)), frame_interval_ps=.5,
                       full_snapshot_interval_ps=50., archive_only_checkpoint_interval_ps=250.,
                       energy_vector_method='Direct total potential at all 14 labels, all force groups, unchanged resident state'),
                   storage=dict(estimated_output_bytes=ESTIMATED_OUTPUT_BYTES, minimum_free_bytes=MINIMUM_FREE_BYTES,
                       basis='Measured completed v2 capture 2464656697 bytes (2.2954 GiB); allow 6 GiB for extra ions/vectors/JSON and 8 GiB remaining free'),
                   scope='Bounded access only, two unequilibrated initial histories; no thermodynamic odds or confidence intervals')
    return summary, systems, sources, top, groups, (A, B, core)


class BudgetIntegrator(mm.LangevinMiddleIntegrator):
    def __init__(self, seed):
        super().__init__(T * unit.kelvin, 1 / unit.picosecond, DT * unit.picosecond)
        self.reserved_steps = 0
        self.setConstraintTolerance(1e-6)
        self.setRandomNumberSeed(seed)
        self.setIntegrationForceGroups(-1)

    def step(self, n):
        require(type(n) is int and n == SAMPLE_STEPS and self.reserved_steps + n <= FINAL_STEPS,
                'Integration budget exceeded')
        self.reserved_steps += n # Count steps even if the engine call fails
        return super().step(n)


class FreshContext(mm.Context):
    def __init__(self, *args, **kwargs):
        self.sealed = False
        self.calls = dict(positions=0, box=0, position_constraints=0, velocity_generation=0, velocity_constraints=0)
        super().__init__(*args, **kwargs)

    def one(self, key, function, *args):
        require(not self.sealed and self.calls[key] == 0, 'Repeated/runtime initialization: ' + key)
        self.calls[key] += 1
        return function(*args)

    def setPositions(self, x): return self.one('positions', super().setPositions, x)
    def setPeriodicBoxVectors(self, *v): return self.one('box', super().setPeriodicBoxVectors, *v)
    def applyConstraints(self, t): return self.one('position_constraints', super().applyConstraints, t)
    def setVelocitiesToTemperature(self, t, seed): return self.one('velocity_generation', super().setVelocitiesToTemperature, t, seed)
    def applyVelocityConstraints(self, t): return self.one('velocity_constraints', super().applyVelocityConstraints, t)
    def seal(self):
        require(all(v == 1 for v in self.calls.values()), 'Incomplete fresh initialization')
        self.sealed = True
    def setVelocities(self, *a): raise RuntimeError('Only fresh seeded velocity generation is permitted')
    def setTime(self, *a): raise RuntimeError('Time reset forbidden')
    def setStepCount(self, *a): raise RuntimeError('Step reset forbidden')
    def setState(self, *a): raise RuntimeError('State replacement forbidden')
    def loadCheckpoint(self, *a): raise RuntimeError('Checkpoint continuation forbidden')
    def reinitialize(self, *a): raise RuntimeError('Context reinitialization forbidden')


def state_arrays(context, forces=False):
    state = context.getState(getPositions=True, getVelocities=True, getParameters=True, getEnergy=forces, getForces=forces)
    arrays = dict(xyz_nm=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), np.float64),
                  velocities_nm_ps=np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), np.float64),
                  box_nm=np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer), np.float64))
    if forces:
        arrays['forces_kJ_mol_nm'] = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), np.float64)
    return state, arrays


def state_hashes(arrays):
    return {k: hashlib.sha256(arrays[k].tobytes(order='C')).hexdigest() for k in ('xyz_nm', 'velocities_nm_ps', 'box_nm')}


def identity(context, state, arrays):
    return dict(state_sha256=state_hashes(arrays), time_ps=float(state.getTime().value_in_unit(unit.picosecond)), step=context.getStepCount())


def state_identity(context):
    state, arrays = state_arrays(context)
    return identity(context, state, arrays)


def assert_lambda(context, lam):
    require(tempering.asactual(context) == tempering.parameters(lam), 'Actual complete REST2 label differs')


def total_energy(context):
    value = float(context.getState(getEnergy=True, groups=-1).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    require(math.isfinite(value), 'Nonfinite total potential')
    return value


def direct_energy_vector(context, label_records, propagation_lambda, *, state_reader=state_arrays,
                         energy_reader=total_energy, audit=None):
    """Probe every full Hamiltonian and restore the actual propagation/ramp label."""
    require([r['id'] for r in label_records] == list(range(1, N + 1)), 'Invalid direct-vector label order')
    assert_lambda(context, propagation_lambda)
    before, arrays = state_reader(context)
    before_id = identity(context, before, arrays)
    out = audit if audit is not None else {}
    out.update(propagation_lambda=propagation_lambda, state_identity=before_id,
               U_k_kJ_mol=[], actual_query_parameters=[], stage='probing', query_force_groups_unsigned=0xffffffff)
    try:
        for label in label_records:
            tempering.set_lambda(context, label['lambda'])
            out['actual_query_parameters'].append(tempering.asactual(context))
            value = float(energy_reader(context))
            require(math.isfinite(value), 'Nonfinite direct-vector energy')
            out['U_k_kJ_mol'].append(value)
    finally:
        tempering.set_lambda(context, propagation_lambda)
        out['restored_parameters'] = tempering.asactual(context)
    after, actual = state_reader(context)
    out['final_state_identity'] = identity(context, after, actual)
    require(all(np.array_equal(arrays[k], actual[k]) for k in ('xyz_nm', 'velocities_nm_ps', 'box_nm'))
            and out['final_state_identity'] == before_id, 'Full state or clock changed during direct energy vector')
    assert_lambda(context, propagation_lambda)
    out.update(stage='complete', full_state_exactly_unchanged=True,
               energy_vector_sha256=hashlib.sha256(np.asarray(out['U_k_kJ_mol'], dtype='<f8').tobytes()).hexdigest())
    return out


def log_acceptance(beta, eii, eji, eij, ejj):
    """Four TOTAL energies; exact arithmetic on finite binary floats before rounding."""
    require(all(math.isfinite(float(x)) for x in (beta, eii, eji, eij, ejj)) and beta > 0, 'Invalid exchange energies/beta')
    b, ii, ji, ij, jj = map(lambda x: Fraction.from_float(float(x)), (beta, eii, eji, eij, ejj))
    value = b * (ii + jj - ji - ij)
    if value >= 0:
        return 0.
    try:
        return float(value)
    except OverflowError:
        return -math.inf


def attempt_exchange(ci, cj, ii, jj, li, lj, permutation, caches, label_records, rng, pending,
                     write_pending, *, identity_reader=state_identity):
    """One paused edge; one draw, one pending write, mapping committed only after both writes."""
    require(sorted(permutation) == list(range(1, N + 1)) and ii != jj
            and permutation[ii] == li and permutation[jj] == lj, 'Invalid current label holders')
    for context, index, label in ((ci, ii, li), (cj, jj, lj)):
        assert_lambda(context, label_records[label - 1]['lambda'])
        require(identity_reader(context) == caches[index]['state_identity'], 'Stale energy-vector configuration/box/clock')
    eii, eji = (caches[ii]['U_k_kJ_mol'][k - 1] for k in (li, lj))
    eij, ejj = (caches[jj]['U_k_kJ_mol'][k - 1] for k in (li, lj))
    loga = log_acceptance(BETA, eii, eji, eij, ejj)
    pending['rng_before'] = rng.bit_generator.state
    raw = float(rng.random()) # One draw per attempted edge
    u, logu = 1. - raw, math.log(1. - raw)
    accepted = logu <= loga
    pending.update(stage='decision_before_pair_write', rng_after=rng.bit_generator.state,
                   energy_argument_order=['U_i_x_i', 'U_j_x_i', 'U_i_x_j', 'U_j_x_j'],
                   total_energies_kJ_mol=[eii, eji, eij, ejj], beta_mol_kJ=BETA,
                   cached_vector_sha256=[caches[k]['energy_vector_sha256'] for k in (ii, jj)],
                   cached_state_identities=[caches[k]['state_identity'] for k in (ii, jj)],
                   actual_pair_parameters_before=[tempering.asactual(ci), tempering.asactual(cj)],
                   uniform_raw_rng=raw, uniform=u, log_uniform=logu,
                   log_acceptance=loga if math.isfinite(loga) else '-inf', accepted=accepted,
                   pair_writes_completed=[False, False])
    write_pending() # Save the draw before touching either resident
    updated = permutation.copy()
    if accepted:
        for which, context, target in ((0, ci, lj), (1, cj, li)):
            tempering.set_lambda(context, label_records[target - 1]['lambda'])
            pending['pair_writes_completed'][which] = True
        assert_lambda(ci, label_records[lj - 1]['lambda'])
        assert_lambda(cj, label_records[li - 1]['lambda'])
        updated[ii], updated[jj] = updated[jj], updated[ii]
    for context, index in ((ci, ii), (cj, jj)):
        require(identity_reader(context) == caches[index]['state_identity'], 'State changed across paused pair')
    pending.update(stage='complete', permutation_after=updated.copy(), pair_update_complete=True,
                   actual_pair_parameters_after=[tempering.asactual(ci), tempering.asactual(cj)],
                   full_pair_states_exactly_unchanged=True)
    return updated


class Recorder:
    def __init__(self, folder, spec, system, top, groups, regions, source, label_records):
        self.folder, self.spec, self.system = folder, spec, system
        self.groups, self.regions, self.source, self.labels = groups, regions, source, label_records
        self.geom = HairpinGeometry(top)
        self.reference = self.geom.chirality(source['xyz_nm'][:382], None)
        constraints = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
        self.pairs = np.array([[u, v] for u, v, d in constraints], int)
        self.lengths = np.array([d.value_in_unit(unit.nanometer) for u, v, d in constraints])
        bond = next(f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce))
        self.bonds = np.array([(int(bond.getBondParameters(i)[0]), int(bond.getBondParameters(i)[1]))
                              for i in range(bond.getNumBonds()) if max(bond.getBondParameters(i)[:2]) < 382], int)
        self.mass = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(5596))
        self.rows, self.xs, self.ions, self.boxes = [], [], [], []
        self.chunks = self.frames = 0
        self.last_arrays = self.last_query = self.cache = self.last_vector_probe = None
        for name in ('chunks', 'full_snapshots', 'checkpoints', 'initialization'):
            (folder / name).mkdir()

    def record(self, context, interval=None, stage=None):
        state, arrays = state_arrays(context, True)
        self.last_arrays = arrays
        pe = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        ke = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
        time, step = float(state.getTime().value_in_unit(unit.picosecond)), context.getStepCount()
        self.last_query = dict(potential_repr=repr(pe), kinetic_repr=repr(ke), time_ps=time, step=step, stage=stage, interval=interval)
        require(np.isfinite([pe, ke, time]).all() and all(np.isfinite(v).all() for v in arrays.values()), 'Nonfinite state/energy/force')
        xyz, box = arrays['xyz_nm'], arrays['box_nm']
        rna, volume = xyz[:382], float(np.linalg.det(box))
        faces = np.linalg.norm(np.cross(box[[1, 2, 0]], box[[2, 0, 1]]), axis=1)
        require(volume > 0 and np.all(faces > 0) and min(volume / faces) > 2., 'Box incompatible with 1 nm cutoff')
        av, bv, cv = [boundary.evaluate(region, rna) for region in self.regions]
        values = tempering.asactual(context)
        d57, d58 = packing.distances(rna, self.groups)
        if interval is None:
            require(step == 0 and time == 0., 'Initialization advanced time')
            assert_lambda(context, 1.)
        else:
            assert_lambda(context, interval['lambda_value'])
            require(step == interval['end_step'] and abs(time - interval['elapsed_time_ps']) <= 1e-6, 'Actual interval clock differs')
        core = float(context.getState(getEnergy=True, groups=1 << 30).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        require(math.isfinite(core) and abs(core - cv['energy_kj_mol']) <= .001 + 1e-6 * abs(cv['energy_kj_mol']), 'Core energy mismatch')
        ni, hi, oi = [self.geom.atom(*key) for key in ((5, 'N1'), (5, 'HN1'), (4, 'OP2'))]
        dh, ha = xyz[ni] - xyz[hi], xyz[oi] - xyz[hi]
        q = float(np.linalg.norm(xyz[ni] - xyz[oi]))
        angle = float(np.degrees(np.arccos(np.clip(np.dot(dh, ha) / (np.linalg.norm(dh) * np.linalg.norm(ha)), -1, 1))))
        chiral = self.geom.chirality(rna, None)
        bondvectors = xyz[self.bonds[:, 0]] - xyz[self.bonds[:, 1]]
        bondlength = np.linalg.norm(bondvectors, axis=1)
        require(np.max(abs(bondlength - np.linalg.norm(minimum_image(bondvectors, box), axis=1))) <= 1e-6, 'RNA is not whole')
        residual = abs(np.linalg.norm(minimum_image(xyz[self.pairs[:, 0]] - xyz[self.pairs[:, 1]], box), axis=1) - self.lengths)
        row = dict(actual_parameters=values, context_parameters={k: float(v) for k, v in state.getParameters().items()},
                   context_time_ps=time, actual_step=step, phase='initialization' if interval is None else interval['phase'],
                   initialization_stage=stage, coordinates=dict(q_nm=q, d57_nm=d57, d58_nm=d58),
                   original_A=av['inside'], original_B=bv['inside'], core_intact=cv['inside'], core_distances_nm=cv['values_nm'],
                   A_violations=av['violations'], B_violations=bv['violations'],
                   donor=dict(DA_nm=q, HA_nm=float(np.linalg.norm(ha)), DHA_deg=angle, selected_DA035_angle135=q <= .35 and angle >= 135.),
                   potential_kJ_mol=pe, kinetic_kJ_mol=ke, core_direct_kJ_mol=core, core_analytic_kJ_mol=cv['energy_kj_mol'],
                   temperature_K=2 * ke / ((3 * 5596 - 5260 - 3) * R_KJ), volume_nm3=volume,
                   density_g_cm3=self.mass * 1.66053906660e-3 / volume,
                   max_force_kJ_mol_nm=float(np.max(np.linalg.norm(arrays['forces_kJ_mol_nm'], axis=1))),
                   rms_force_kJ_mol_nm=float(np.sqrt(np.mean(arrays['forces_kJ_mol_nm']**2))),
                   max_constraint_error_nm=float(residual.max()), max_constraint_relative_error=float(np.max(residual / self.lengths)),
                   geometry=dict(chirality_sign_changes=[k for k, v in chiral.items() if v * self.reference[k] <= 0],
                       chirality_nearly_planar=[k for k, v in chiral.items() if abs(v) < 1e-5],
                       min_solute_bond_nm=float(bondlength.min()), max_solute_bond_nm=float(bondlength.max()),
                       C4_Psi5_packing=self.geom.stacking(rna, (4, 5), None)))
        if interval:
            row.update({k: v for k, v in interval.items() if k != 'parameters'})
            self.last_query, self.last_vector_probe = row, {}
            self.cache = direct_energy_vector(context, self.labels, interval['lambda_value'], audit=self.last_vector_probe)
            require(self.cache['state_identity'] == dict(state_sha256=state_hashes(arrays), time_ps=time, step=step),
                    'Recorded coordinates/clock differ from direct-vector configuration')
            row['direct_energy_vector'] = self.cache
            row['reference_U1_kJ_mol'] = self.cache['U_k_kJ_mol'][0]
        self.last_query = row
        return row, arrays, state

    def save_stage(self, context, name):
        row, arrays, state = self.record(context, stage=name)
        base = self.folder / 'initialization' / name
        save_arrays(base.with_suffix('.npz'), arrays)
        new(base.with_suffix('.json'), encoded(row | {'source_displacement_max_abs_nm': float(np.max(abs(arrays['xyz_nm'] - self.source['xyz_nm'])))}))
        new(base.with_suffix('.xml'), xml(state).encode())
        return row

    def add(self, row, arrays):
        self.rows.append(row)
        self.xs.append(arrays['xyz_nm'][:382].copy())
        self.ions.append(arrays['xyz_nm'][list(tempering.IONS)].copy())
        self.boxes.append(arrays['box_nm'].copy())
        self.frames += 1
        if len(self.rows) == CHUNK_SAMPLES:
            self.flush()

    def flush(self, partial=False):
        if not self.rows:
            return
        require(partial or len(self.rows) == CHUNK_SAMPLES, 'Incomplete regular chunk')
        prefix = ('partial_' if partial else 'chunk_') + f'{self.chunks:04d}'
        folder = self.folder / 'chunks'
        arrays = dict(solute_xyz_nm=np.asarray(self.xs, np.float64), ion_xyz_nm=np.asarray(self.ions, np.float64),
                      box_nm=np.asarray(self.boxes, np.float64),
                      step=np.array([r['end_step'] for r in self.rows], np.int64),
                      elapsed_time_ps=np.array([r['elapsed_time_ps'] for r in self.rows], np.float64),
                      phase_code=np.array([r['phase_code'] for r in self.rows], np.int8),
                      label_id=np.array([r['label_id'] for r in self.rows], np.int64),
                      lambda_value=np.array([r['lambda_value'] for r in self.rows], np.float64),
                      actual_parameters=np.array([[r['actual_parameters'][k] for k in tempering.NAMES] for r in self.rows], np.float64),
                      U_k_kJ_mol=np.array([r['direct_energy_vector']['U_k_kJ_mol'] for r in self.rows], np.float64),
                      actual_current_lambda_potential_kJ_mol=np.array([r['potential_kJ_mol'] for r in self.rows], np.float64),
                      completed_sweeps_before_interval=np.array([r['completed_sweeps_before_interval'] for r in self.rows], np.int64))
        save_arrays(folder / (prefix + '.npz'), arrays)
        new(folder / (prefix.replace('chunk_', 'observations_') + '.json'), encoded(self.rows))
        self.chunks += 1
        self.rows, self.xs, self.ions, self.boxes = [], [], [], []


def structural_gate(row):
    g = row['geometry']
    require(not g['chirality_sign_changes'] and g['min_solute_bond_nm'] >= .055 and g['max_solute_bond_nm'] <= .28,
            'Covalent/stereochemistry failure')
    require(100. < row['temperature_K'] < 600. and .5 < row['density_g_cm3'] < 1.6
            and row['max_constraint_relative_error'] <= 1e-4, 'Gross numerical stability failure')


def context_metadata(context, system, integrator, path):
    expected = json.loads(engine.REFERENCE_METADATA.read_text())
    platform = context.getPlatform()
    properties = {k: platform.getPropertyValue(context, k) for k in platform.getPropertyNames()}
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    alpha, nx, ny, nz = nb.getPMEParametersInContext(context)
    alpha = float(alpha.value_in_unit(unit.nanometer**-1)) if hasattr(alpha, 'value_in_unit') else float(alpha)
    mask = integrator.getIntegrationForceGroups() & 0xffffffff
    out = dict(platform=platform.getName(), properties=properties, openmm_version=mm.version.full_version,
               actual_pme_alpha_per_nm=alpha, actual_pme_grid=[nx, ny, nz], integration_force_groups_unsigned=mask,
               integration_groups_0_29_30_included=all(mask & (1 << g) for g in (0, 29, 30)),
               actual_integrator_seed=integrator.getRandomNumberSeed(), recorded_before_initialization_and_warmup=True)
    new(path, encoded(out))
    ordinal = {'DeviceIndex', 'OpenCLPlatformIndex'}
    require(platform.getName() == 'OpenCL' and set(properties) == set(expected['properties'])
            and {k: v for k, v in properties.items() if k not in ordinal} == {k: v for k, v in expected['properties'].items() if k not in ordinal},
            'Unexpected device or precision')
    require('NVIDIA' in properties['DeviceName'] and properties['Precision'] == 'mixed', 'Require NVIDIA OpenCL mixed')
    require(out['openmm_version'] == expected['openmm_version'] and alpha == expected['actual_pme_alpha_per_nm']
            and [nx, ny, nz] == expected['actual_pme_grid'] and out['integration_groups_0_29_30_included'], 'Unexpected OpenMM/PME/force mask')


def run_network(folder, network, summary, systems, sources, top, groups, regions, event):
    folder.mkdir()
    (folder / 'sweeps').mkdir()
    residents, context_refs = [], []
    permutation = list(range(1, N + 1))
    rng = np.random.Generator(np.random.PCG64(SEED_BASE + 1000 * network + 999))
    new(folder / 'rng_initial.json', encoded(rng.bit_generator.state))
    pending, events, completed_sweeps, completed = {}, 0, 0, False
    stage, label_records = 'fresh_initialization', summary['labels']
    context = integrator = rec = c = r = ci = cj = None

    def write_pending():
        atomic(folder / 'exchange_pending.json', pending)

    def full_archive(step, after_sweep):
        require(set(all_locks()) == {LOCK}, 'Concurrent simulation lock')
        for index, resident in enumerate(residents):
            c = resident['context']
            state, arrays = state_arrays(c)
            target = label_records[permutation[index] - 1]['lambda']
            lam = preparation_lambda(step - SAMPLE_STEPS, target) if step <= PREP_STEPS else target
            assert_lambda(c, lam)
            require(c.getStepCount() == step and abs(float(state.getTime().value_in_unit(unit.picosecond)) - step * DT) <= 1e-6,
                    'Full archive clock differs')
            if step % 50000 == 0:
                save_arrays(resident['recorder'].folder / 'full_snapshots' / f'full_{step:07d}.npz', arrays | dict(
                    step=np.int64(step), label_id=np.int64(permutation[index]), lambda_value=np.float64(lam),
                    actual_parameters=np.array([tempering.asactual(c)[k] for k in tempering.NAMES], np.float64),
                    completed_sweeps=np.int64(completed_sweeps), post_sweep=np.bool_(after_sweep), phase_code=np.int8(2 if step > PREP_STEPS else 1)))
            if step % 250000 == 0 or step == FINAL_STEPS:
                new(resident['recorder'].folder / 'checkpoints' / f'checkpoint_{step:07d}.bin', c.createCheckpoint())
            if step == FINAL_STEPS:
                new(resident['recorder'].folder / 'final_state.xml', xml(state).encode())
                save_arrays(resident['recorder'].folder / 'final_state.npz', arrays)

    def propagate(index, start_step, sweeps):
        resident = residents[index]
        spec = interval_spec(network, index + 1, start_step, permutation[index], sweeps, label_records)
        if start_step < PREP_STEPS:
            tempering.set_lambda(resident['context'], spec['lambda_value'])
        else:
            assert_lambda(resident['context'], spec['lambda_value'])
        event('INTEGRATION_RESERVED', network_id=network, resident_id=index + 1,
              **{k: spec[k] for k in ('start_step', 'end_step', 'label_id', 'phase', 'completed_sweeps_before_interval')})
        resident['integrator'].step(SAMPLE_STEPS)
        row, arrays, _ = resident['recorder'].record(resident['context'], spec)
        resident['recorder'].add(row, arrays)
        structural_gate(row)

    try:
        require(set(all_locks()) == {LOCK}, 'Concurrent simulation lock')
        for spec in [s for s in summary['residents'] if s['network_id'] == network]:
            require(set(all_locks()) == {LOCK}, 'Concurrent simulation lock')
            number = spec['resident_id']
            rf = folder / f'resident_{number:02d}'
            rf.mkdir()
            system, source = systems[network, number], sources[spec['source_id']]
            new(rf / 'system.xml', xml(system).encode())
            new(rf / 'config.json', encoded(spec))
            rec = Recorder(rf, spec, system, top, groups, regions, source, label_records)
            new(rf / 'initialization' / 'chirality_reference.json', encoded(rec.reference))
            save_arrays(rf / 'initialization' / 'raw_source.npz', {k: source[k] for k in ('xyz_nm', 'box_nm')})
            integrator = BudgetIntegrator(spec['seeds']['integrator'])
            event('CONTEXT_RESERVED', network_id=network, resident_id=number)
            context = FreshContext(system, integrator, mm.Platform.getPlatformByName('OpenCL'), {'Precision': 'mixed'})
            residents.append(dict(context=context, integrator=integrator, recorder=rec))
            context_refs.append(weakref.ref(context))
            context_metadata(context, system, integrator, rf / 'context_metadata.json')
            assert_lambda(context, 1.)
            context.setPeriodicBoxVectors(*[mm.Vec3(*v) * unit.nanometer for v in source['box_nm']])
            context.setPositions(source['xyz_nm'] * unit.nanometer)
            rec.save_stage(context, 'actual_raw')
            context.applyConstraints(1e-6)
            rec.save_stage(context, 'projected')
            event('MINIMIZATION_RESERVED', network_id=network, resident_id=number, tolerance_kJ_mol_nm=10, max_iterations=1000)
            mm.LocalEnergyMinimizer.minimize(context, 10 * unit.kilojoule_per_mole / unit.nanometer, 1000)
            rec.save_stage(context, 'minimized')
            context.setVelocitiesToTemperature(T * unit.kelvin, spec['seeds']['velocity'])
            context.applyVelocityConstraints(1e-6)
            structural_gate(rec.save_stage(context, 'fresh_velocities'))
            context.seal()
            new(rf / 'initialization' / 'actions.json', encoded(context.calls))
        require(len(residents) == N, 'Incomplete resident network')
        event('NETWORK_FRESH_INITIALIZATION_COMPLETE', network_id=network, residents=N)
        stage = 'preparation'
        for start in range(0, PREP_STEPS, SAMPLE_STEPS):
            for index in range(N):
                propagate(index, start, 0)
            if (start + SAMPLE_STEPS) % 50000 == 0:
                full_archive(start + SAMPLE_STEPS, False)
        stage = 'stationary'
        for cycle in range(1, CYCLES + 1):
            start = PREP_STEPS + (cycle - 1) * 1000
            for index in range(N):
                propagate(index, start, cycle - 1)
                propagate(index, start + SAMPLE_STEPS, cycle - 1)
            caches = [resident['recorder'].cache for resident in residents]
            before = [state_identity(resident['context']) for resident in residents]
            require(all(before[i] == caches[i]['state_identity'] for i in range(N)), 'Endpoint matrix cache is stale')
            matrix = np.asarray([cache['U_k_kJ_mol'] for cache in caches], dtype='<f8')
            require(matrix.shape == (N, N) and np.isfinite(matrix).all(), 'Invalid direct energy matrix')
            matrix_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
            pre_permutation = permutation.copy()
            for edge_index, (li, lj) in enumerate(EDGES, 1):
                ii, jj = permutation.index(li), permutation.index(lj)
                ci, cj = residents[ii]['context'], residents[jj]['context']
                pending = dict(network_id=network, cycle=cycle, edge_index=edge_index, event_index=events + 1,
                               elapsed_time_ps=200. + cycle, stationary_time_ps=cycle, labels=[li, lj],
                               residents=[ii + 1, jj + 1], permutation_before=permutation.copy(),
                               energy_matrix_sha256=matrix_hash, stage='begin')
                permutation = attempt_exchange(ci, cj, ii, jj, li, lj, permutation, caches, label_records, rng, pending, write_pending)
                append(folder / 'exchange_events.jsonl', pending)
                events += 1
            after = [state_identity(resident['context']) for resident in residents]
            require(before == after, 'Full resident state/clock changed across paused sweep')
            for index, resident in enumerate(residents):
                assert_lambda(resident['context'], label_records[permutation[index] - 1]['lambda'])
            completed_sweeps = cycle
            new(folder / 'sweeps' / f'sweep_{cycle:04d}.json', encoded(dict(network_id=network, cycle=cycle,
                elapsed_time_ps=200. + cycle, permutation_before=pre_permutation, permutation_after=permutation.copy(),
                first_event_index=events - len(EDGES) + 1, last_event_index=events, pre_state_identities=before,
                post_state_identities=after, energy_matrix_sha256=matrix_hash, energy_matrix_resident_rows_label_columns=matrix.tolist(),
                full_state_exactly_unchanged=True, no_propagation_during_sweep=True)))
            if (PREP_STEPS + cycle * 1000) % 50000 == 0:
                full_archive(PREP_STEPS + cycle * 1000, True)
            if cycle % 10 == 0:
                event('STATIONARY_PROGRESS', network_id=network, cycle=cycle, elapsed_time_ps=200. + cycle, exchange_events=events)
        require(events == 26000 and completed_sweeps == CYCLES and all(r['recorder'].frames == 4400
                and r['recorder'].chunks == 220 and not r['recorder'].rows and r['integrator'].reserved_steps == FINAL_STEPS
                for r in residents), 'Incomplete network counts')
        new(folder / 'rng_final.json', encoded(rng.bit_generator.state))
        new(folder / 'final_permutation.json', encoded(permutation))
        for index, r in enumerate(residents, 1):
            new(r['recorder'].folder / 'status.json', encoded(dict(state='complete', network_id=network, resident_id=index,
                steps=FINAL_STEPS, frames=4400, chunks=220, preparation_frames=400, stationary_frames=4000,
                final_label_id=permutation[index - 1])))
        result = dict(status='COMPLETE_NETWORK_REST2_RNA_IONS', network_id=network, residents=N, frames=61600,
                      preparation_frames=5600, stationary_frames=56000, exchange_attempts=events, sweeps=completed_sweeps,
                      MD_steps=30800000, final_permutation=permutation,
                      artifact_sha256={str(p): sha(p) for p in folder.rglob('*') if p.is_file()})
        completed = True
    except BaseException as error:
        readbacks, retention_errors = [], []
        for index, r in enumerate(residents, 1):
            rec = r['recorder']
            for action, operation in (
                ('flush_partial', lambda: rec.flush(partial=True)),
                ('save_last_query', lambda: (
                    save_arrays(rec.folder / 'failure_last_query.npz', rec.last_arrays) if rec.last_arrays is not None else None,
                    new(rec.folder / 'failure_last_query.json', encoded(safe_failure(rec.last_query))) if rec.last_query is not None else None,
                    new(rec.folder / 'failure_energy_probe.json', encoded(safe_failure(rec.last_vector_probe))) if rec.last_vector_probe is not None else None))):
                try:
                    operation()
                except BaseException as retained_error:
                    retention_errors.append(dict(resident_id=index, action=action, error=repr(retained_error)))
            try:
                state, arrays = state_arrays(r['context'])
                save_arrays(rec.folder / 'failure_actual_state.npz', arrays)
                readbacks.append(dict(resident_id=index, state_identity=identity(r['context'], state, arrays),
                    actual_parameters=tempering.asactual(r['context']), reserved_steps=r['integrator'].reserved_steps))
            except BaseException as retained_error:
                readbacks.append(dict(resident_id=index, readback_error=repr(retained_error), reserved_steps=r['integrator'].reserved_steps))
        new(folder / 'failure.json', encoded(safe_failure(dict(status='FAILED_NETWORK_NO_RETRY_NO_CONTINUATION',
            network_id=network, stage=stage, error=repr(error), traceback=traceback.format_exc(), completed_exchange_events=events,
            completed_sweeps=completed_sweeps, current_permutation=permutation, pending_exchange=pending,
            actual_context_readbacks=readbacks, retention_errors=retention_errors, rng_state=rng.bit_generator.state))))
        raise
    finally:
        residents.clear()
        context = integrator = rec = c = r = ci = cj = resident = None
        gc.collect()
        disposal = dict(constructed_contexts=len(context_refs), context_wrappers_still_alive=sum(ref() is not None for ref in context_refs),
                        network_complete_before_disposal=completed)
        new(folder / 'context_disposal.json', encoded(disposal))
        if completed:
            require(disposal['context_wrappers_still_alive'] == 0, 'Contexts not disposed before next network')
    result['artifact_sha256'][str(folder / 'context_disposal.json')] = sha(folder / 'context_disposal.json')
    new(folder / 'report.json', encoded(result))
    return result


def read_bound_report(release, key, expected_status):
    path = Path(release[key])
    require(sha(path) == release[key + '_sha256'], 'Changed bound report: ' + key)
    report = json.loads(path.read_text())
    require(report['status'] == expected_status and report['MD_steps'] == 0, 'Unpassed validation: ' + key)
    for p, h in report.get('source_and_code_sha256', {}).items():
        require(sha(p) == h, 'Changed validation dependency: ' + p)
    for p, h in report.get('artifact_sha256', {}).items():
        require(sha(p) == h, 'Changed validation artifact: ' + p)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--prepare-output', type=Path, help='Write the context-free preparation report to a new file')
    parser.add_argument('--release', type=Path)
    args = parser.parse_args()
    summary, systems, sources, top, groups, regions = prepare()
    if not args.execute:
        destination = args.prepare_output or PREPARED
        new(destination, encoded(summary))
        print(json.dumps(dict(status=summary['status'], prepared=str(destination), sha256=sha(destination), Contexts=0, MD_steps=0)))
        return
    require(args.release is not None, 'Explicit root release required')
    release = json.loads(args.release.read_text())
    require(release['status'] == 'ROOT_ALLOCATED_FIXED_REST2_RNA_IONS' and release['producer_sha256'] == sha(__file__)
            and release['prepared_sha256'] == sha(PREPARED) and json.loads(PREPARED.read_text()) == json.loads(encoded(summary)),
            'Release/source preparation mismatch')
    checked = read_bound_report(release, 'validation', 'PASS_PROSPECTIVE_REST2_RUNNER_CHECKS_NO_CONTEXT')
    require(checked['producer_sha256'] == sha(__file__) and checked['prepared_sha256'] == sha(PREPARED), 'Runner checks are stale')
    static = read_bound_report(release, 'static_validation', 'PASS_REST2_REFERENCE_FIXED_PARAMETER_ORACLE_ZERO_MD')
    capacity = read_bound_report(release, 'capacity_validation', 'PASS_REST2_14_RESIDENT_CAPACITY_ZERO_MD')
    for evidence in (static, capacity):
        require(evidence['dynamic_system_sha256'] == summary['dynamic_system_sha256']
                and evidence['source_and_code_sha256'][str(Path(tempering.__file__))] == sha(tempering.__file__)
                and evidence['Context_wrappers_alive_after_disposal'] == 0,
                'Validation used a different REST2 family')
    require(capacity['Context_attempts'] == 14 and capacity['max_simultaneously_live'] == 14
            and capacity['post_warmup_x_v_box_exactly_preserved'] and len(capacity['vector_timings_seconds']) == 14,
            'Missing changed-engine capacity/state/timing evidence')
    require(len(release['analysis_files_sha256']) >= 2 and str(HERE / 'ANALYSIS_PLAN.txt') in release['analysis_files_sha256']
            and all(sha(p) == h for p, h in release['analysis_files_sha256'].items()), 'Bound complete analysis plan/code absent or changed')
    minimum_free = release['minimum_free_bytes']
    require(type(minimum_free) is int and minimum_free >= MINIMUM_FREE_BYTES
            and shutil.disk_usage(HERE).free >= minimum_free, 'Insufficient prospective storage reserve')
    output = Path(release['output']).resolve()
    require(output.parent == HERE and not output.exists() and not ATTEMPT.exists() and not all_locks(),
            'Fresh exclusive one-shot execution required')
    output.mkdir()
    new(ATTEMPT, encoded(dict(release=str(args.release.resolve()), release_sha256=sha(args.release), output=str(output),
                             created_utc=datetime.now(timezone.utc).isoformat())))
    new(LOCK, encoded(dict(output=str(output))))

    def event(name, **values):
        append(output / 'events.jsonl', dict(event=name, utc=datetime.now(timezone.utc).isoformat(), **values))

    power_api = previous_power = None
    restore_error = None
    try:
        require(os.name == 'nt', 'Reviewed execution requires this Windows host')
        power_api = ctypes.windll.kernel32.SetThreadExecutionState
        power_api.argtypes, power_api.restype = [ctypes.c_uint], ctypes.c_uint
        previous_power = int(power_api(0x80000001))
        new(output / 'power_inhibition.json', encoded(dict(request_flags_hex='0x80000001', request='ES_CONTINUOUS|ES_SYSTEM_REQUIRED',
            previous_thread_state=previous_power, success=previous_power != 0, display_or_away_mode_requested=False,
            persistent_power_settings_changed=False)))
        require(previous_power != 0, 'SetThreadExecutionState request failed')
        require(set(all_locks()) == {LOCK}, 'Concurrent simulation lock')
        new(output / 'prepared.json', encoded(summary))
        new(output / 'release.json', encoded(release))
        new(output / 'topology.pdb', (MODEL.parent / 'topology.pdb').read_bytes())
        new(output / 'storage_initial.json', encoded(dict(free_bytes=shutil.disk_usage(HERE).free, required_free_bytes=minimum_free,
            estimated_output_bytes=ESTIMATED_OUTPUT_BYTES)))
        reports = []
        for network in (1, 2):
            event('NETWORK_STARTED', network_id=network)
            reports.append(run_network(output / f'network_{network:02d}', network, summary, systems, sources, top, groups, regions, event))
            event('NETWORK_CONTEXTS_DISPOSED', network_id=network)
        for path, h in summary['source_and_code_sha256'].items():
            require(sha(path) == h, 'Bound input changed during campaign')
        for key in ('validation', 'static_validation', 'capacity_validation'):
            require(sha(release[key]) == release[key + '_sha256'], 'Bound validation changed during campaign')
        for path, h in release['analysis_files_sha256'].items():
            require(sha(path) == h, 'Bound analysis changed during campaign')
        require(sha(args.release) == json.loads(ATTEMPT.read_text())['release_sha256'], 'Release changed during campaign')
        require(sum(r['frames'] for r in reports) == 123200 and sum(r['exchange_attempts'] for r in reports) == 52000,
                'Wrong total allocation')
        event('CAMPAIGN_COMPLETE', frames=123200, exchange_attempts=52000, MD_steps=61600000)
        report = dict(status=PASS, networks=[dict(network_id=i, path=str(output / f'network_{i:02d}' / 'report.json'),
            sha256=sha(output / f'network_{i:02d}' / 'report.json')) for i in (1, 2)], frames=123200,
            exchange_attempts=52000, MD_steps=61600000, source_and_code_sha256=summary['source_and_code_sha256'],
            release_sha256=sha(args.release), scope='Bounded feasibility; no thermodynamic odds, ratio or confidence interval')
    except BaseException as error:
        new(output / 'failure.json', encoded(dict(status='FAILED_CAMPAIGN_NO_RETRY_NO_CONTINUATION', error=repr(error), traceback=traceback.format_exc())))
        raise
    finally:
        if power_api is not None and previous_power:
            try:
                result = int(power_api(previous_power))
                new(output / 'power_restore.json', encoded(dict(requested_previous_thread_state=previous_power, return_value=result, success=result != 0)))
                if result == 0:
                    restore_error = 'SetThreadExecutionState restoration returned zero'
            except BaseException as error:
                restore_error = repr(error)
                if not (output / 'power_restore.json').exists():
                    new(output / 'power_restore.json', encoded(dict(success=False, error=restore_error)))
        if LOCK.exists():
            LOCK.unlink()
    if restore_error is not None:
        new(output / 'failure.json', encoded(dict(status='FAILED_RUNTIME_POWER_RESTORATION_MOLECULAR_DATA_RETAINED', error=restore_error)))
        raise RuntimeError(restore_error)
    report['artifact_sha256'] = {str(p): sha(p) for p in output.iterdir() if p.is_file()}
    new(output / 'report.json', encoded(report))
    print(json.dumps(dict(status=PASS, report=str(output / 'report.json'), sha256=sha(output / 'report.json'))))


if __name__ == '__main__':
    main()
