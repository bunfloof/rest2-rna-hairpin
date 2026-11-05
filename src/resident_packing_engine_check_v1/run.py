"""Bounded zero-step resident engine check; default is Context-free preparation."""
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import openmm as mm
from openmm import app, unit

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
from stationary_packing_bias_v1 import packing

N = 14
MODEL = R/'stationary_AB_sources_v1/prepared_v2/manifest.json'
SYSTEM = R/'stationary_AB_sources_v1/prepared_v2/models/chiND_transfer/system.xml'
REFERENCE_METADATA = R/'v7_d57_wall_ablation_device_v2/actual_diagnostic_v1/arm_01/context_metadata.json'
PINS = {MODEL: '26192238f72effbdfe794b5e85a620e050346891b2e73d74739088a483f18fd9',
        SYSTEM: 'fcb480d9a2c9a8d006b0657f698a7a8a0adb20f0ba2005ec64c6e4cfd1a91952',
        Path(packing.__file__): 'ea225adabac4cabccc305c7ffa07cdda47601cd189c3fb3788e3d35bd688955e',
        REFERENCE_METADATA: 'c375ef2dae69f4182c5a4446d0f175982398f967ff7c8da711cf5fa16f6be36f'}
ZERO = dict(zip(packing.NAMES, (0., .6, 0., .8)))
TEST_A = dict(zip(packing.NAMES, (100., .6, 100., .8)))
TEST_B = dict(zip(packing.NAMES, (100., .9, 100., 1.1)))
LOCK = HERE/'CAMPAIGN_RUNNING.lock'
ATTEMPT = HERE/'ATTEMPT.json'
PREPARED = HERE/'prepared.json'

def require(ok, message):
    if not ok: raise ValueError(message)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def xml(obj): return mm.XmlSerializer.serialize(obj)
def clone(obj): return mm.XmlSerializer.deserialize(xml(obj))
def encoded(data): return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
def new(path, data):
    with Path(path).open('xb') as f: f.write(data)
def save_arrays(path, arrays):
    with Path(path).open('xb') as f: np.savez_compressed(f, **arrays)
def all_locks():
    return sorted({p for pattern in ('RUNNING.lock', '*.EXECUTION.lock', 'CAMPAIGN_RUNNING.lock', '*_launch.lock') for p in R.rglob(pattern) if p.is_file()})

class ZeroStepIntegrator(mm.LangevinMiddleIntegrator):
    def step(self, *args, **kwargs): raise RuntimeError('No integration authorized in resident engine check')

class ResidentContext(mm.Context):
    """Enforce one initialization write per resident state field."""
    def __init__(self, *args, **kwargs):
        self._sealed = False
        self._writes = {'positions': 0, 'velocities': 0, 'box': 0}
        super().__init__(*args, **kwargs)
    def _write(self, key, function, *args):
        require(not self._sealed and self._writes[key] == 0, 'Resident state replacement forbidden: '+key)
        function(*args); self._writes[key] += 1
    def setPositions(self, x): self._write('positions', super().setPositions, x)
    def setVelocities(self, x): self._write('velocities', super().setVelocities, x)
    def setPeriodicBoxVectors(self, *box): self._write('box', super().setPeriodicBoxVectors, *box)
    def seal(self):
        require(self._writes == {'positions': 1, 'velocities': 1, 'box': 1}, 'Incomplete resident initialization')
        self._sealed = True
    def setState(self, *a, **k): raise RuntimeError('State replacement forbidden')
    def loadCheckpoint(self, *a, **k): raise RuntimeError('Checkpoint loading forbidden')
    def reinitialize(self, *a, **k): raise RuntimeError('Reinitialization forbidden')
    def setVelocitiesToTemperature(self, *a, **k): raise RuntimeError('Velocity generation forbidden')
    def applyConstraints(self, *a, **k): raise RuntimeError('Projection forbidden')
    def applyVelocityConstraints(self, *a, **k): raise RuntimeError('Velocity projection forbidden')

def prepare():
    """Deserialize only; no Context, platform selection, or new molecular outcomes."""
    pins = {str(HERE/'PLAN.txt'): sha(HERE/'PLAN.txt'), str(Path(__file__).resolve()): sha(__file__)}
    for p, expected in PINS.items():
        require(sha(p) == expected, 'Changed pinned source: '+str(p)); pins[str(p)] = expected
    manifest = json.loads(MODEL.read_text())
    require(manifest['status'] == 'PREPARED_CONTEXT_FREE_COMMON_AB_SOURCES_NOT_INITIALIZED_OR_EQUILIBRATED', 'Wrong common source package')
    topology_path = MODEL.parent/'topology.pdb'
    selected = {s['id']: s for s in manifest['sources'] if s['id'] in ('H_D', 'H_L')}
    require(set(selected) == {'H_D', 'H_L'}, 'Missing fixed old sources')
    sources = {}
    for history, source in selected.items():
        p = Path(source['coordinates_archive'])
        for f in (p, topology_path):
            expected = manifest['artifact_sha256'][str(f)]
            require(sha(f) == expected, 'Changed packaged artifact'); pins[str(f)] = expected
        with np.load(p, allow_pickle=False) as z:
            require(set(z.files) == {'xyz_nm', 'velocities_nm_ps', 'box_nm', 'step'} and int(z['step']) == 100000, 'Wrong source frame')
            arrays = {k: z[k].copy() for k in ('xyz_nm', 'velocities_nm_ps', 'box_nm')}
        require(arrays['xyz_nm'].shape == arrays['velocities_nm_ps'].shape == (5596, 3) and arrays['box_nm'].shape == (3, 3), 'Wrong source shape')
        require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values()), 'Invalid source arrays')
        sources[history] = arrays
    base = mm.XmlSerializer.deserialize(SYSTEM.read_text())
    require(base.getNumParticles() == 5596 and base.getNumConstraints() == 5260 and base.getNumForces() == 7, 'Wrong native common System')
    require([f.getForceGroup() for f in base.getForces()] == [0, 0, 0, 0, 0, 0, 30], 'Unexpected source force groups')
    topology = app.PDBFile(str(topology_path)).topology
    groups = packing.base_groups(topology)
    systems = []; specifications = []
    for index in range(1, N+1):
        system = clone(base); bar = next(f for f in system.getForces() if isinstance(f, mm.MonteCarloBarostat))
        old_seed = bar.getRandomNumberSeed(); bar.setRandomNumberSeed(20279200+index)
        system.addForce(packing.make_force(groups, 5596, ZERO, force_group=31))
        restored = clone(system); restored.removeForce(7)
        next(f for f in restored.getForces() if isinstance(f, mm.MonteCarloBarostat)).setRandomNumberSeed(old_seed)
        require(xml(restored) == xml(base), 'Changed more than packing force and metadata seed')
        systems.append(system)
        specifications.append({'resident': index, 'history': 'H_D' if index % 2 else 'H_L', 'barostat_seed': 20279200+index,
            'integrator_seed': 20279300+index, 'system_sha256': hashlib.sha256(xml(system).encode()).hexdigest()})
    summary = {'status': 'PREPARED_ONLY_ZERO_CONTEXTS_ZERO_MD', 'maximum_residents': N, 'resident_specifications': specifications,
        'packing_groups': groups, 'initial_zero_label': ZERO, 'arbitrary_test_labels': {'A': TEST_A, 'B': TEST_B}, 'source_and_code_sha256': pins,
        'requested_properties': {'Precision': 'mixed'}, 'source_initialization': 'One exact old x/v/box write, alternating H_D/H_L; no A source.',
        'physical_model': 'Our official-source chiND canonical internal-connector transfer; root-selected first feasibility model, with IDRP subsequent sensitivity still required.',
        'scope': 'Engine capacity and complete-label bookkeeping only; not production windows, sampling allocation, acceptance statistics or equilibrium validation.'}
    return summary, systems, sources, groups

def arrays_and_energy(context, archive_path, force_groups=-1, full_forces=False):
    state = context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=full_forces, getParameters=True, groups=force_groups)
    arrays = {'xyz_nm': np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), np.float64),
        'velocities_nm_ps': np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond), np.float64),
        'box_nm': np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer), np.float64)}
    if full_forces: arrays['forces_kJ_mol_nm'] = np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer), np.float64)
    energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    kinetic = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
    # Preserve raw results before finite/state assertions, including failure arrays.
    save_arrays(archive_path, arrays)
    new(Path(archive_path).with_suffix('.raw_query.json'), encoded({'potential_kJ_mol_repr': repr(energy), 'kinetic_kJ_mol_repr': repr(kinetic),
        'query_force_groups_unsigned': force_groups & 0xffffffff, 'full_forces_requested': full_forces,
        'time_ps_repr': repr(state.getTime().value_in_unit(unit.picosecond)), 'step': context.getStepCount()}))
    require(np.isfinite([energy, kinetic]).all() and all(np.isfinite(x).all() for x in arrays.values()), 'Nonfinite E/F or state')
    require(arrays['xyz_nm'].shape == arrays['velocities_nm_ps'].shape == (5596, 3) and arrays['box_nm'].shape == (3, 3), 'Unexpected actual state shape')
    if full_forces: require(arrays['forces_kJ_mol_nm'].shape == (5596, 3), 'Unexpected actual force shape')
    require(state.getTime().value_in_unit(unit.picosecond) == 0. and context.getStepCount() == 0, 'Unexpected nonzero time/step')
    return arrays, {'potential_kJ_mol': energy, 'kinetic_kJ_mol': kinetic, 'time_ps': 0., 'step': 0,
                    'actual_label': packing.actual_parameters(context), 'query_force_groups_unsigned': force_groups & 0xffffffff}

def unchanged(actual, baseline):
    require(all(np.array_equal(actual[k], baseline[k]) for k in ('xyz_nm', 'velocities_nm_ps', 'box_nm')), 'Resident x/v/box changed after warm-up')

def metadata(context, system, integrator, expected, path):
    platform = context.getPlatform(); properties = {k: platform.getPropertyValue(context, k) for k in platform.getPropertyNames()}
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    alpha, nx, ny, nz = nonbonded.getPMEParametersInContext(context)
    alpha = float(alpha.value_in_unit(unit.nanometer**-1)) if hasattr(alpha, 'value_in_unit') else float(alpha)
    mask = integrator.getIntegrationForceGroups() & 0xffffffff
    out = {'platform': platform.getName(), 'properties': properties, 'openmm_version': mm.version.full_version,
        'actual_pme_alpha_per_nm': alpha, 'actual_pme_grid': [nx, ny, nz], 'integration_force_groups_unsigned': mask,
        'integration_groups_0_30_31_included': all(mask & (1 << g) for g in (0, 30, 31)), 'actual_integrator_seed': integrator.getRandomNumberSeed(),
        'recorded_before_initialization_and_warmup': True}
    new(path, encoded(out))
    ordinal = {'DeviceIndex', 'OpenCLPlatformIndex'}
    require(platform.getName() == 'OpenCL' and set(properties) == set(expected['properties']) and
        {k: v for k, v in properties.items() if k not in ordinal} == {k: v for k, v in expected['properties'].items() if k not in ordinal}, 'Unexpected device or precision')
    require('NVIDIA' in properties['DeviceName'] and properties['Precision'] == 'mixed', 'Require NVIDIA OpenCL mixed')
    require(out['openmm_version'] == expected['openmm_version'] and alpha == expected['actual_pme_alpha_per_nm'] and [nx, ny, nz] == expected['actual_pme_grid'], 'Changed reviewed OpenMM/PME metadata')
    require(out['integration_groups_0_30_31_included'], 'Integrator mask omits required Force group')
    return out

def reviewed_completion(path, expected_sha):
    require(path is not None and expected_sha and sha(path) == expected_sha, 'Explicit reviewed complete-analysis hash required')
    analysis = json.loads(Path(path).read_text())
    require(analysis['status'] == 'COMPLETE_CHIND_FOUR_ARM_MODEL_COMPARISON_NOT_EQUILIBRIUM' and analysis['counts']['arms'] == 4 and analysis['counts']['new_frames'] == 3200, 'chiND analysis is incomplete')
    report_path = Path(analysis['capture_report'])
    require(sha(report_path) == analysis['capture_report_sha256'], 'Completed capture report differs')
    report = json.loads(report_path.read_text())
    require(report['status'] == 'COMPLETE_FIXED_CHIND_SUGAR_COMPARISON_NOT_EQUILIBRIUM' and report['contexts'] == 4 and report['total_steps'] == 1600000, 'chiND capture is incomplete')
    require(not (report_path.parent/'failure.json').exists() and not (Path(path).parent/'failure.json').exists(), 'Completed source also reports failure')
    return {'reviewed_analysis': str(Path(path).resolve()), 'reviewed_analysis_sha256': expected_sha, 'terminal_capture_report': str(report_path), 'terminal_capture_report_sha256': sha(report_path)}

def execute(summary, systems, sources, groups, output, gate):
    require(output.parent == HERE and not output.exists(), 'Use a fresh output directly under runner folder')
    require(not ATTEMPT.exists() and not all_locks(), 'Prior attempt or active simulation lock; no retry/concurrent GPU work')
    output.mkdir(); new(ATTEMPT, encoded({'output': str(output), 'created_utc': datetime.now(timezone.utc).isoformat(), 'prepared_sha256': sha(PREPARED), **gate}))
    new(LOCK, encoded({'output': str(output), 'scope': 'Resident zero-step engine check'}))
    residents = []; stage = 'begin'; queries = []; max_live = 0; context_attempts = 0
    ledger_path = output/'events.jsonl'
    def event(name, **fields):
        with ledger_path.open('ab') as f: f.write((json.dumps({'event': name, 'utc': datetime.now(timezone.utc).isoformat(), **fields}, allow_nan=False)+'\n').encode())
    def bias_query(index, tag):
        resident = residents[index]
        arrays, row = arrays_and_energy(resident['context'], output/f'bias_query_{len(queries)+1:02d}.npz', 1 << 31)
        unchanged(arrays, resident['warm'])
        d57, d58 = packing.distances(arrays['xyz_nm'], groups)
        analytic = packing.energy_kJ_mol(d57, d58, row['actual_label'])
        error = abs(row['potential_kJ_mol']-analytic)
        row.update(resident=index+1, tag=tag, d57_nm=d57, d58_nm=d58, analytic_bias_kJ_mol=analytic, absolute_error_kJ_mol=error, state_unchanged=True)
        queries.append(row); new(output/f'bias_query_{len(queries):02d}.json', encoded(row))
        require(error <= .001+1e-6*abs(analytic), 'Direct/analytic packing energy differs')
        return row
    def pair_update(left, right, tag):
        desired = [packing.parameters(left), packing.parameters(right)]
        before = [packing.actual_parameters(residents[i]['context']) for i in (0, 1)]
        event('PAIR_UPDATE_BEGIN', tag=tag, before=before, desired=desired)
        # No integration exists anywhere in this program. Any error aborts execute.
        for i in (0, 1): packing.set_parameters(residents[i]['context'], desired[i])
        require([packing.actual_parameters(residents[i]['context']) for i in (0, 1)] == desired, 'Incomplete pair label update')
        for i in (0, 1): bias_query(i, tag)
        event('PAIR_UPDATE_COMPLETE', tag=tag, actual=desired)
    try:
        require(set(all_locks()) == {LOCK}, 'Another simulation lock appeared')
        new(output/'preparation.json', encoded(summary)); new(output/'execution_gate.json', encoded(gate))
        reference = json.loads(REFERENCE_METADATA.read_text())
        for spec, system in zip(summary['resident_specifications'], systems):
            index = spec['resident']; stage = 'allocate_resident_'+str(index)
            require(set(all_locks()) == {LOCK}, 'Another simulation lock appeared')
            folder = output/f'resident_{index:02d}'; folder.mkdir(); new(folder/'system.xml', xml(system).encode()); new(folder/'specification.json', encoded(spec))
            integrator = ZeroStepIntegrator(310.15*unit.kelvin, 1/unit.picosecond, .001*unit.picosecond)
            integrator.setConstraintTolerance(1e-6); integrator.setRandomNumberSeed(spec['integrator_seed']); integrator.setIntegrationForceGroups(-1)
            context_attempts += 1; event('CONTEXT_ALLOCATION_RESERVED', resident=index, attempt=context_attempts)
            context = ResidentContext(system, integrator, mm.Platform.getPlatformByName('OpenCL'), summary['requested_properties'])
            residents.append({'context': context, 'integrator': integrator, 'system': system, 'folder': folder}); max_live = len(residents)
            metadata(context, system, integrator, reference, folder/'context_metadata.json')
            source = sources[spec['history']]
            context.setPeriodicBoxVectors(*[mm.Vec3(*v)*unit.nanometer for v in source['box_nm']])
            context.setPositions(source['xyz_nm']*unit.nanometer); context.setVelocities(source['velocities_nm_ps']*unit.nanometer/unit.picosecond); context.seal()
            stage = 'warm_resident_'+str(index)
            warm, energy = arrays_and_energy(context, folder/'post_warmup_full.npz', full_forces=True)
            residents[-1]['warm'] = warm
            require(energy['actual_label'] == ZERO, 'Wrong initial zero-strength label')
            new(folder/'warmup.json', encoded(energy | {'max_force_kJ_mol_nm': float(np.max(np.linalg.norm(warm['forces_kJ_mol_nm'], axis=1))),
                'source_readback_max_abs': {k: float(np.max(abs(warm[k]-source[k]))) for k in source}, 'initialization_writes': context._writes,
                'source_readback_scope': 'Initial mixed-representation differences retained; subsequent label writes compare exactly to these warmed arrays.'}))
            event('RESIDENT_WARMED', resident=index, simultaneously_live=len(residents), MD_steps=0)
        require(len(residents) == N, 'Not all requested residents remain alive')
        stage = 'all_14_live_full_queries'; event('ALL_14_RESIDENTS_LIVE', count=len(residents))
        require(set(all_locks()) == {LOCK}, 'Another simulation lock appeared')
        for index, resident in enumerate(residents, 1):
            arrays, row = arrays_and_energy(resident['context'], resident['folder']/'all_14_live_full.npz', full_forces=True); unchanged(arrays, resident['warm'])
            new(resident['folder']/'all_14_live.json', encoded(row | {'resident_count_at_query': len(residents), 'state_unchanged': True}))
        stage = 'two_resident_arbitrary_label_tests'
        pair_update(TEST_A, TEST_B, 'test_initial_A_B')
        # Four label/configuration energies on fixed warmed states; restore each probe.
        for index, old, other in ((0, TEST_A, TEST_B), (1, TEST_B, TEST_A)):
            packing.set_parameters(residents[index]['context'], other); bias_query(index, 'counterfactual_other_label')
            packing.set_parameters(residents[index]['context'], old); bias_query(index, 'counterfactual_probe_restored')
        pair_update(TEST_B, TEST_A, 'deterministic_accepted_pair_update_B_A')
        pair_update(TEST_A, TEST_B, 'accepted_pair_restored_A_B')
        pair_update(ZERO, ZERO, 'original_zero_labels_restored')
        stage = 'final_resident_preservation'
        for resident in residents:
            arrays, row = arrays_and_energy(resident['context'], resident['folder']/'final_resident_state.npz', 1 << 31); unchanged(arrays, resident['warm'])
            require(row['actual_label'] == ZERO and row['potential_kJ_mol'] == 0., 'Packing label not restored')
            new(resident['folder']/'final_label.json', encoded(row))
        for p, expected in summary['source_and_code_sha256'].items(): require(sha(p) == expected, 'Input changed during check')
        event('COMPLETE', max_simultaneously_live=max_live, Context_attempts=context_attempts, MD_steps=0)
        report = {'status': 'PASS_14_RESIDENT_ZERO_STEP_PACKING_ENGINE_CHECK_NOT_SAMPLING_VALIDATION', 'Context_attempts': context_attempts,
            'max_simultaneously_live': max_live, 'all_14_full_force_warmed_and_requeried_while_live': True, 'MD_steps': 0,
            'bias_queries': queries, 'pair_update_and_restoration_complete': True, 'post_warmup_x_v_box_exactly_preserved': True,
            'source_and_code_sha256': summary['source_and_code_sha256'], 'execution_gate': gate,
            'artifact_sha256': {str(p): sha(p) for p in output.rglob('*') if p.is_file()},
            'scope': summary['scope']}
        new(output/'report.json', encoded(report)); return report
    except BaseException as error:
        labels = []
        for resident in residents:
            try: labels.append({k: repr(v) for k, v in packing.actual_parameters(resident['context']).items()})
            except BaseException as label_error: labels.append({'readback_error': repr(label_error)})
        failure = {'status': 'FAILED_RESIDENT_ENGINE_CHECK_STOPPED_NO_RETRY', 'stage': stage, 'error': repr(error), 'traceback': traceback.format_exc(),
            'Context_attempts': context_attempts, 'max_simultaneously_live': max_live, 'MD_steps': 0, 'available_actual_labels': labels,
            'no_integration_after_any_partial_pair_update': True, 'retained_artifact_sha256': {str(p): sha(p) for p in output.rglob('*') if p.is_file()}}
        new(output/'failure.json', encoded(failure)); raise
    finally:
        residents.clear()
        context = integrator = resident = None
        gc.collect()
        if LOCK.exists(): LOCK.unlink()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--output', type=Path)
    parser.add_argument('--prepared-sha256'); parser.add_argument('--reviewed-chind-analysis', type=Path); parser.add_argument('--reviewed-chind-analysis-sha256')
    args = parser.parse_args(); summary, systems, sources, groups = prepare()
    if not args.execute:
        new(PREPARED, encoded(summary))
        print(json.dumps({'status': summary['status'], 'prepared': str(PREPARED), 'sha256': sha(PREPARED), 'Contexts': 0, 'MD_steps': 0})); return
    require(args.output is not None and args.prepared_sha256 and sha(PREPARED) == args.prepared_sha256, 'Reviewed frozen preparation and fresh output required')
    require(json.loads(PREPARED.read_text()) == json.loads(encoded(summary)), 'Prepared code, sources or test plan changed')
    gate = reviewed_completion(args.reviewed_chind_analysis, args.reviewed_chind_analysis_sha256)
    report = execute(summary, systems, sources, groups, args.output.resolve(), gate)
    print(json.dumps({'status': report['status'], 'report': str(args.output.resolve()/'report.json'), 'sha256': sha(args.output.resolve()/'report.json')}))

if __name__ == '__main__': main()
