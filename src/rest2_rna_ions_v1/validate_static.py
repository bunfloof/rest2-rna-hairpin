"""Prospective REST2 oracle/capacity checks. Default: file-only preparation.

--execute --reference: exactly 3 dynamic + 9 independent fixed Reference Contexts.
--execute --capacity: at most 14 simultaneous OpenCL mixed Contexts, zero MD.
No integration, projection, minimization, thermal velocity draw or checkpoint load.
Execution is reserved for an explicit root allocation; preparing/importing is inert.
"""
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import argparse
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
import weakref
import xml.etree.ElementTree as ET

import numpy as np
import openmm as mm
from openmm import app, unit

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(HERE))
from stationary_AB_sources_v1 import manifest as source_manifest
import tempering

MODEL = R/'stationary_AB_sources_v1/prepared_v2/manifest.json'
SYSTEM = MODEL.parent/'models/chiND_transfer/system.xml'
TOPOLOGY = MODEL.parent/'topology.pdb'
BUILDER = HERE/'builder_manifest.json'
ADMISSION = R/'v7_d57_wall_ablation_device_v2/actual_diagnostic_v1/arm_01/context_metadata.json'
LOCK = HERE/'STATIC_EXECUTION.lock'
T = 310.15
LAMBDAS = (1.0, 0.75, T/600.0)
ENERGY_ATOL = 1e-5
ENERGY_RTOL = 1e-10
FORCE_ATOL = 1e-5
FORCE_RTOL = 1e-9
REFERENCE_PASS = 'PASS_REST2_REFERENCE_FIXED_PARAMETER_ORACLE_ZERO_MD'
CAPACITY_PASS = 'PASS_REST2_14_RESIDENT_CAPACITY_ZERO_MD'
PINS = {
    Path(source_manifest.__file__): '691382067a0f4f38436b55a77d2888748d3dc95fccbd7702095c5bfb3ea008b4',
    SYSTEM: 'fcb480d9a2c9a8d006b0657f698a7a8a0adb20f0ba2005ec64c6e4cfd1a91952',
    TOPOLOGY: '558199717fb3b29d74885a7333d9b2941ccdb686c5336f47e53c1c9c08326eb7',
    Path(tempering.__file__): '0653d3e45e203c4b39fe9a9542c6907aaaf72dec33856cfd3ec4699824a6d480',
    BUILDER: '8ae94531ab97911c6700f269ce533725067695ed8638813268f9e20af50985f7',
    ADMISSION: 'c375ef2dae69f4182c5a4446d0f175982398f967ff7c8da711cf5fa16f6be36f',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xml(obj):
    return mm.XmlSerializer.serialize(obj)


def clone(obj):
    return mm.XmlSerializer.deserialize(xml(obj))


def new_json(path, value):
    with Path(path).open('x', encoding='utf8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def one_force(system, kind):
    found = [f for f in system.getForces() if isinstance(f, kind)]
    require(len(found) == 1, 'Ambiguous native force: '+kind.__name__)
    return found[0]


def independent_partition(topology, base):
    """Derive from actual native atom/residue identity, not builder index constants."""
    atoms = list(topology.atoms())
    rna = {a.index for a in atoms if a.residue.index < 12}
    water = {a.index for a in atoms if a.residue.name == 'HOH'}
    ions = {a.index for a in atoms if a.residue.name in ('NA', 'CL')}
    require(len(rna) == 382 and len(water) == 5139 and len(ions) == 75, 'Partition counts differ')
    require(Counter(atoms[i].residue.name for i in ions) == Counter(NA=43, CL=32), 'Ion counts differ')
    require(not (rna & water or rna & ions or water & ions), 'Partition overlaps')
    hot = rna | ions
    require(hot | water == set(range(5596)), 'Partition incomplete')
    require(all((a.index in hot) == (b.index in hot) for a, b in topology.bonds()), 'Covalent hot/cold boundary')
    tree = ET.fromstring(xml(base))
    nb = next(f for f in tree.find('Forces') if f.get('type') == 'NonbondedForce')
    q = [Decimal(v.get('q')) for v in nb.find('Particles')]
    sums = {name: sum((q[i] for i in ids), Decimal(0)) for name, ids in
            (('RNA', rna), ('ions', ions), ('hot', hot), ('cold', water))}
    require(sums == dict(RNA=Decimal(-11), ions=Decimal(11), hot=Decimal(0), cold=Decimal(0)), 'Net charges differ')
    return hot, rna, {'RNA_count': len(rna), 'ion_count': len(ions), 'water_atom_count': len(water),
                      'charge_sums_e': {k: str(v) for k, v in sums.items()}, 'hot_indices': sorted(hot)}


def fixed_oracle(base, hot, rna, lam):
    """Independent native fixed-parameter construction; NEVER calls tempering.build.

    Only native particle q/epsilon, hot-hot exception products/epsilon, and native
    PeriodicTorsion coefficients are scaled. No globals/custom correction are added.
    """
    require(math.isfinite(lam) and 0 < lam <= 1, 'Invalid oracle lambda')
    system = clone(base)
    nb = one_force(system, mm.NonbondedForce)
    require(nb.getNumGlobalParameters() == nb.getNumParticleParameterOffsets() == nb.getNumExceptionParameterOffsets() == 0,
            'Oracle must start from native parameter records')
    for i in range(nb.getNumParticles()):
        if i in hot:
            q, sig, eps = nb.getParticleParameters(i)
            nb.setParticleParameters(i, q*math.sqrt(lam), sig, eps*lam)
    hot_exceptions = 0
    for i in range(nb.getNumExceptions()):
        a, b, qp, sig, eps = nb.getExceptionParameters(i)
        require((a in hot) == (b in hot), 'Oracle hot/cold exception')
        if a in hot:
            nb.setExceptionParameters(i, a, b, qp*lam, sig, eps*lam)
            hot_exceptions += 1
    torsion = one_force(system, mm.PeriodicTorsionForce)
    for i in range(torsion.getNumTorsions()):
        a, b, c, d, n, phase, k = torsion.getTorsionParameters(i)
        require({a, b, c, d} <= rna, 'Oracle non-RNA torsion')
        torsion.setTorsionParameters(i, a, b, c, d, n, phase, k*lam)
    require(hot_exceptions == 2115 and torsion.getNumTorsions() == 1348, 'Oracle term counts differ')
    for i, force in enumerate(base.getForces()):
        if not isinstance(force, (mm.NonbondedForce, mm.PeriodicTorsionForce)):
            require(xml(system.getForce(i)) == xml(force), 'Oracle edited unscaled force')
    require(system.getNumParticles() == base.getNumParticles() and system.getNumConstraints() == base.getNumConstraints(),
            'Oracle changed system size')
    require(all(system.getParticleMass(i) == base.getParticleMass(i) for i in range(base.getNumParticles())), 'Oracle masses differ')
    require(all(system.getConstraintParameters(i) == base.getConstraintParameters(i) for i in range(base.getNumConstraints())),
            'Oracle constraints differ')
    if lam == 1.0:
        require(xml(system) == xml(base), 'Reference oracle is not exactly the native System')
    return system


def prepare():
    """File/deserialization operations only. No Context or Platform selection."""
    pins = {str(HERE/'PLAN.txt'): sha(HERE/'PLAN.txt'), str(Path(__file__).resolve()): sha(__file__)}
    for path, expected in PINS.items():
        require(sha(path) == expected, 'Changed pinned input: '+str(path))
        pins[str(path)] = expected
    manifest, pins[str(MODEL)] = source_manifest.load_manifest(MODEL)
    base = mm.XmlSerializer.deserialize(SYSTEM.read_text())
    topology = app.PDBFile(str(TOPOLOGY)).topology
    hot, rna, partition = independent_partition(topology, base)
    dynamic, build_metadata = tempering.build(base, topology)
    builder = json.loads(BUILDER.read_text())
    dynamic_sha = hashlib.sha256(xml(dynamic).encode()).hexdigest()
    require(dynamic_sha == builder['metadata']['tempered_system_sha256'], 'Dynamic System differs from reviewed build')
    require(partition['hot_indices'] == build_metadata['hot_indices'], 'Builder and independent partitions differ')
    tree = ET.fromstring(xml(dynamic)); forces = tree.find('Forces')
    require(forces[-1].get('type') == 'CustomTorsionForce', 'Missing correction')
    forces.remove(forces[-1]); node = next(f for f in forces if f.get('type') == 'NonbondedForce')
    for tag in ('GlobalParameters', 'ParticleOffsets', 'ExceptionOffsets'):
        node.find(tag).clear()
    restored = mm.XmlSerializer.deserialize(ET.tostring(tree, encoding='unicode'))
    require(xml(restored) == xml(base), 'Independent inverse does not restore native System')
    oracles = {lam: fixed_oracle(base, hot, rna, lam) for lam in LAMBDAS}
    sources = {}
    for source in manifest['sources']:
        name = source['id']; path = Path(source['coordinates_archive'])
        paths = [path] + ([path.with_name('box_nm.npy')] if name == 'A' else [])
        for item in paths:
            expected = manifest['artifact_sha256'][str(item)]
            require(sha(item) == expected, 'Changed coordinate source')
            pins[str(item)] = expected
        if name == 'A':
            xyz = np.load(path, allow_pickle=False); box = np.load(paths[1], allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as archive:
                xyz = archive['xyz_nm'].copy(); box = archive['box_nm'].copy()
        require(xyz.shape == (5596, 3) and box.shape == (3, 3), 'Source dimensions differ')
        require(xyz.dtype == box.dtype == np.float64 and np.isfinite(xyz).all() and np.isfinite(box).all(), 'Invalid source')
        sources[name] = dict(xyz_nm=xyz, box_nm=box)
    require(set(sources) == {'A', 'H_D', 'H_L'}, 'Missing fixed history')
    summary = dict(status='PREPARED_REST2_VALIDATION_ZERO_CONTEXTS_ZERO_MD', source_and_code_sha256=pins,
        dynamic_system_sha256=dynamic_sha, partition=partition, oracle_lambdas=list(LAMBDAS),
        oracle_system_sha256={str(lam): hashlib.sha256(xml(v).encode()).hexdigest() for lam, v in oracles.items()},
        reference_budget=dict(Context_attempts=12, maximum_simultaneously_live=2, MD_steps=0),
        capacity_budget=dict(Context_attempts=14, maximum_simultaneously_live=14, MD_steps=0),
        tolerances=dict(energy_absolute_kJ_mol=ENERGY_ATOL, energy_relative=ENERGY_RTOL,
                        force_component_absolute_kJ_mol_nm=FORCE_ATOL, force_component_relative=FORCE_RTOL,
                        state_and_parameters='exact after warmup'),
        source_initialization='Raw packaged positions and own box, deterministic zero velocities; no projection/minimization/thermal draw.',
        fixed_oracle='Independent native NB particle/exception and PeriodicTorsion parameter edits; no builder call.',
        scope='Prepared code only; explicit execution flag and reviewed root allocation required.')
    return summary, dynamic, oracles, sources


class ZeroStepIntegrator(mm.LangevinMiddleIntegrator):
    def step(self, *args, **kwargs):
        raise RuntimeError('Zero MD budget: integration forbidden')


class StaticContext(mm.Context):
    def __init__(self, *args, **kwargs):
        self.writes = dict(positions=0, velocities=0, box=0)
        super().__init__(*args, **kwargs)

    def once(self, key, method, *args):
        require(self.writes[key] == 0, 'Repeated static state write: '+key)
        self.writes[key] += 1
        return method(*args)

    def setPositions(self, value): return self.once('positions', super().setPositions, value)
    def setVelocities(self, value): return self.once('velocities', super().setVelocities, value)
    def setPeriodicBoxVectors(self, *value): return self.once('box', super().setPeriodicBoxVectors, *value)
    def setState(self, *a, **k): raise RuntimeError('State replacement forbidden')
    def loadCheckpoint(self, *a, **k): raise RuntimeError('Checkpoint loading forbidden')
    def reinitialize(self, *a, **k): raise RuntimeError('Reinitialization forbidden')
    def applyConstraints(self, *a, **k): raise RuntimeError('Projection forbidden')
    def applyVelocityConstraints(self, *a, **k): raise RuntimeError('Velocity projection forbidden')
    def setVelocitiesToTemperature(self, *a, **k): raise RuntimeError('Thermal velocity draw forbidden')


class ContextBudget:
    def __init__(self, limit, live_limit, output):
        self.limit = limit; self.live_limit = live_limit; self.output = output
        self.attempts = 0; self.max_live = 0; self.refs = []

    def create(self, system, platform_name, properties, path):
        gc.collect()
        alive = sum(ref() is not None for ref in self.refs)
        require(self.attempts < self.limit and alive < self.live_limit, 'Context budget exceeded')
        self.attempts += 1
        new_json(path/'context_reserved.json', dict(attempt=self.attempts, live_before=alive, platform=platform_name, MD_steps=0))
        integrator = ZeroStepIntegrator(T*unit.kelvin, 1/unit.picosecond, .001*unit.picosecond)
        integrator.setConstraintTolerance(1e-6); integrator.setIntegrationForceGroups(-1)
        integrator.setRandomNumberSeed(20297000+self.attempts)
        context = StaticContext(system, integrator, mm.Platform.getPlatformByName(platform_name), properties)
        self.refs.append(weakref.ref(context)); self.max_live = max(self.max_live, alive+1)
        return context, integrator


def metadata(context, system, integrator, path, gpu=False):
    platform = context.getPlatform()
    props = {k: platform.getPropertyValue(context, k) for k in platform.getPropertyNames()}
    alpha, nx, ny, nz = one_force(system, mm.NonbondedForce).getPMEParametersInContext(context)
    alpha = float(alpha.value_in_unit(unit.nanometer**-1)) if hasattr(alpha, 'value_in_unit') else float(alpha)
    row = dict(platform=platform.getName(), properties=props, openmm_version=mm.version.full_version,
        actual_pme_alpha_per_nm=alpha, actual_pme_grid=[nx, ny, nz],
        integration_force_groups_unsigned=integrator.getIntegrationForceGroups() & 0xffffffff,
        integration_groups_0_29_30_included=all((integrator.getIntegrationForceGroups() & 0xffffffff) & (1 << g)
                                             for g in (0, 29, 30)),
        recorded_before_initialization_and_warmup=True)
    new_json(path, row)
    require(row['integration_force_groups_unsigned'] == 0xffffffff, 'Incomplete integration mask')
    if gpu:
        expected = json.loads(ADMISSION.read_text()); ordinals = {'DeviceIndex', 'OpenCLPlatformIndex'}
        require(platform.getName() == 'OpenCL' and props.get('Precision') == 'mixed' and 'NVIDIA' in props.get('DeviceName', ''), 'Wrong GPU platform')
        require({k:v for k,v in props.items() if k not in ordinals} ==
                {k:v for k,v in expected['properties'].items() if k not in ordinals}, 'Changed GPU properties')
        require(row['openmm_version'] == expected['openmm_version'] and alpha == expected['actual_pme_alpha_per_nm'] and
                row['actual_pme_grid'] == expected['actual_pme_grid'], 'Changed admitted PME/version')
    return row


def initialize(context, source):
    context.setPeriodicBoxVectors(*[mm.Vec3(*v)*unit.nanometer for v in source['box_nm']])
    context.setPositions(source['xyz_nm']*unit.nanometer)
    context.setVelocities(np.zeros((5596, 3))*unit.nanometer/unit.picosecond)


def snapshot(context, prefix):
    state = context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True, getParameters=True, groups=-1)
    arrays = dict(xyz_nm=np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), np.float64),
        velocities_nm_ps=np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond), np.float64),
        box_nm=np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer), np.float64),
        forces_kJ_mol_nm=np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer), np.float64))
    energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    elapsed = float(state.getTime().value_in_unit(unit.picosecond)); step = context.getStepCount()
    with Path(str(prefix)+'.npz').open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    row = dict(potential_kJ_mol_repr=repr(energy), time_ps_repr=repr(elapsed), step=step,
               actual_parameters={k:float(v) for k,v in state.getParameters().items()}, force_groups_unsigned=0xffffffff)
    new_json(Path(str(prefix)+'.json'), row)
    require(math.isfinite(energy) and all(np.isfinite(v).all() for v in arrays.values()), 'Nonfinite static energy/force/state')
    require(elapsed == 0 and step == 0, 'Nonzero static clock')
    return arrays, energy


def unchanged(actual, baseline):
    require(all(np.array_equal(actual[k], baseline[k]) for k in ('xyz_nm', 'velocities_nm_ps', 'box_nm')), 'Post-warmup state changed')


def compare_values(dynamic, fixed, de, fe):
    energy_error = abs(de-fe); energy_limit = ENERGY_ATOL+ENERGY_RTOL*max(abs(de), abs(fe))
    delta = np.abs(dynamic['forces_kJ_mol_nm']-fixed['forces_kJ_mol_nm'])
    limits = FORCE_ATOL+FORCE_RTOL*np.maximum(np.abs(dynamic['forces_kJ_mol_nm']), np.abs(fixed['forces_kJ_mol_nm']))
    return dict(energy_absolute_error_kJ_mol=energy_error, energy_limit_kJ_mol=energy_limit,
        force_component_max_absolute_error_kJ_mol_nm=float(delta.max()),
        force_component_rms_error_kJ_mol_nm=float(np.sqrt(np.mean(delta*delta))),
        maximum_force_tolerance_ratio=float((delta/limits).max()),
        passes=bool(energy_error <= energy_limit and np.all(delta <= limits)))


def fixed_query(system, source, folder, budget):
    folder.mkdir(); context = integrator = None
    try:
        context, integrator = budget.create(system, 'Reference', {}, folder)
        meta = metadata(context, system, integrator, folder/'context_metadata.json')
        initialize(context, source)
        arrays, energy = snapshot(context, folder/'full_query')
        return arrays, energy, meta
    finally:
        context = integrator = None; gc.collect()


def reference_history(name, dynamic, oracles, source, output, budget):
    folder = output/name; folder.mkdir(); context = integrator = None; rows = []
    try:
        context, integrator = budget.create(dynamic, 'Reference', {}, folder)
        meta = metadata(context, dynamic, integrator, folder/'context_metadata.json')
        initialize(context, source); warm, warm_energy = snapshot(context, folder/'warmup_lambda1')
        require(tempering.asactual(context) == tempering.parameters(1.), 'Wrong reference defaults')
        for index, lam in enumerate(LAMBDAS):
            tempering.set_lambda(context, lam)
            actual, energy = snapshot(context, folder/f'dynamic_{index:02d}')
            unchanged(actual, warm)
            require(tempering.asactual(context) == tempering.parameters(lam), 'Dynamic parameters differ')
            fixed, fixed_energy, fixed_meta = fixed_query(oracles[lam], source, folder/f'fixed_{index:02d}', budget)
            require(meta['actual_pme_alpha_per_nm'] == fixed_meta['actual_pme_alpha_per_nm'] and
                    meta['actual_pme_grid'] == fixed_meta['actual_pme_grid'], 'Reference PME implementations differ')
            unchanged(actual, fixed)
            comparison = compare_values(actual, fixed, energy, fixed_energy)
            row = dict(source=name, lambda_value=lam, dynamic_energy_kJ_mol=energy, fixed_energy_kJ_mol=fixed_energy, **comparison)
            new_json(folder/f'comparison_{index:02d}.json', row)
            require(comparison['passes'], 'Reference fixed-parameter energy/force mismatch')
            tempering.set_lambda(context, 1.)
            restored, restored_energy = snapshot(context, folder/f'restored_{index:02d}')
            unchanged(restored, warm)
            require(tempering.asactual(context) == tempering.parameters(1.), 'Reference globals not restored')
            restored_comparison = compare_values(restored, warm, restored_energy, warm_energy)
            require(restored_comparison['passes'], 'Restored reference energy/force changed')
            row.update(parameter_restoration=True, post_warmup_state_unchanged=True, restored_reference_comparison=restored_comparison)
            rows.append(row)
        return rows
    finally:
        context = integrator = None; gc.collect()


def gpu_memory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return dict(utc=datetime.now(timezone.utc).isoformat(), returncode=result.returncode,
                stdout=result.stdout.strip(), stderr=result.stderr.strip(), scope='Read-only memory receipt; no throughput claim')


def capacity(dynamic, sources, output, budget, runner_path, runner_hash):
    require(runner_path.resolve() == HERE/'run.py' and sha(runner_path) == runner_hash, 'Explicit frozen runner hash required')
    spec = importlib.util.spec_from_file_location('rest2_capacity_runner', runner_path)
    runner = importlib.util.module_from_spec(spec); sys.modules[spec.name] = runner; spec.loader.exec_module(runner)
    runner_pins = {str(path): expected for path, expected in runner.PINS.items()}
    for path, expected in runner_pins.items():
        require(sha(path) == expected, 'Changed direct-vector runner dependency: '+path)
    _, runner_pins[str(MODEL)] = source_manifest.load_manifest(MODEL)
    labels = runner.labels()
    require(len(labels) == 14, 'Capacity needs the fixed 14-label ladder')
    lambdas = [float(label['lambda']) for label in labels]
    require(np.allclose(lambdas, T/np.geomspace(T, 600., 14), rtol=1e-14, atol=0), 'Changed capacity ladder')
    residents = []; context = integrator = None; receipts = [gpu_memory()]
    metas = []; timings = []; queries = []
    try:
        for i in range(14):
            folder = output/f'resident_{i+1:02d}'; folder.mkdir(); system = clone(dynamic)
            context, integrator = budget.create(system, 'OpenCL', {'Precision':'mixed'}, folder)
            residents.append(dict(context=context, integrator=integrator, system=system, folder=folder))
            metas.append(metadata(context, system, integrator, folder/'context_metadata.json', gpu=True))
            require(metas[-1] == metas[0], 'Resident platform properties/PME admission differ within capacity cohort')
            name = ('A', 'H_D', 'H_L')[i % 3]; initialize(context, sources[name]); tempering.set_lambda(context, lambdas[i])
            warm, energy = snapshot(context, folder/'post_warmup_full')
            residents[-1].update(warm=warm, source=name)
            new_json(folder/'warmup.json', dict(source=name, lambda_value=lambdas[i], energy_kJ_mol=energy,
                                              actual_parameters=tempering.asactual(context)))
        receipts.append(gpu_memory())
        for i, resident in enumerate(residents):
            context = resident['context']; folder = resident['folder']
            before, _ = snapshot(context, folder/'before_vector'); unchanged(before, resident['warm'])
            start = time.perf_counter()
            audit = {}
            try:
                result = runner.direct_energy_vector(context, labels, lambdas[i], audit=audit)
            finally:
                new_json(folder/'direct_vector.json', runner.safe_failure(audit))
            duration = time.perf_counter()-start
            after, _ = snapshot(context, folder/'after_vector'); unchanged(after, before)
            require(tempering.asactual(context) == tempering.parameters(lambdas[i]), 'Vector did not restore both globals')
            require(result['full_state_exactly_unchanged'] and len(result['U_k_kJ_mol']) == 14 and
                    np.isfinite(result['U_k_kJ_mol']).all(), 'Incomplete/nonfinite direct vector')
            require(result['actual_query_parameters'] == [tempering.parameters(lam) for lam in lambdas],
                    'Direct vector actual query globals differ from all 14 fixed labels')
            timings.append(duration); queries.append(dict(resident_id=i+1, source=resident['source'], propagation_lambda=lambdas[i],
                                                         elapsed_seconds=duration, post_warmup_state_unchanged=True))
        receipts.append(gpu_memory())
        return dict(context_metadata=metas, label_lambdas=lambdas, vector_timings_seconds=timings, vector_records=queries,
                    gpu_memory_receipts=receipts, post_warmup_x_v_box_exactly_preserved=True,
                    capture_kernel_path=str(runner_path.resolve()), capture_kernel_sha256=runner_hash,
                    capture_kernel_dependencies_sha256=runner_pins,
                    timing_scope='Fourteen full direct vectors after warmup with 14 live residents; no MD timing or extrapolated speedup.')
    finally:
        context = integrator = resident = None; residents.clear(); gc.collect()


def all_locks():
    return sorted({p for pattern in ('RUNNING.lock', '*.EXECUTION.lock', '*_EXECUTION.lock', 'CAMPAIGN_RUNNING.lock', '*_launch.lock')
                   for p in R.rglob(pattern) if p.is_file()})


def execute(mode, prepared, dynamic, oracles, sources, output, runner_path=None, runner_hash=None):
    require(output.parent == HERE and not output.exists(), 'Fresh output directory directly under validator folder required')
    require(not all_locks() and not LOCK.exists(), 'Concurrent simulation/static check lock')
    output.mkdir(); new_json(LOCK, dict(mode=mode, output=str(output), MD_steps=0))
    budget = ContextBudget(12 if mode == 'reference' else 14, 2 if mode == 'reference' else 14, output)
    result = None; success = False
    try:
        new_json(output/'prepared.json', prepared)
        if mode == 'reference':
            comparisons = []
            for name in ('A', 'H_D', 'H_L'):
                comparisons.extend(reference_history(name, dynamic, oracles, sources[name], output, budget))
            require(len(comparisons) == 9, 'Incomplete Reference oracle cohort')
            result = dict(status=REFERENCE_PASS, comparisons=comparisons, post_warmup_x_v_box_exactly_preserved=True)
        else:
            require(runner_path is not None and runner_hash, 'Capacity requires frozen runner path/hash')
            result = dict(status=CAPACITY_PASS, **capacity(dynamic, sources, output, budget, runner_path, runner_hash))
        require(budget.attempts == budget.limit, 'Incomplete Context cohort')
        gc.collect(); alive = sum(ref() is not None for ref in budget.refs)
        require(alive == 0, 'Context wrapper retained at successful completion')
        new_json(output/'disposal.json', dict(completed=True, constructed_wrappers=len(budget.refs),
            wrappers_still_alive=alive, caveat='Process termination remains a separate observation.'))
        result.update(mode=mode, Context_attempts=budget.attempts, max_simultaneously_live=budget.max_live, MD_steps=0,
            source_and_code_sha256=dict(prepared['source_and_code_sha256']), dynamic_system_sha256=prepared['dynamic_system_sha256'],
            tolerances=prepared['tolerances'], Context_wrappers_alive_after_disposal=alive,
            created_utc=datetime.now(timezone.utc).isoformat(), scope='Zero-step engine/scaling validation, not sampling validation')
        if mode == 'capacity':
            result['source_and_code_sha256'].update(result['capture_kernel_dependencies_sha256'])
            result['source_and_code_sha256'][str(runner_path.resolve())] = runner_hash
            result['capacity_additional_provenance_note'] = 'prepared.json binds file-only model/oracles; report additionally binds the explicitly supplied capture kernel and dependencies.'
        result['artifact_sha256'] = {str(p):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
        new_json(output/'report.json', result); success = True
        return result
    except BaseException as error:
        new_json(output/'failure.json', dict(status='FAILED_REST2_ZERO_STEP_CHECK_NO_AUTOMATIC_RETRY', mode=mode,
            error=repr(error), traceback=traceback.format_exc(), Context_attempts=budget.attempts,
            max_simultaneously_live=budget.max_live, MD_steps=0, raw_results_retained=True))
        raise
    finally:
        gc.collect()
        if not (output/'disposal.json').exists():
            new_json(output/'disposal.json', dict(completed=success, constructed_wrappers=len(budget.refs),
                wrappers_still_alive=sum(ref() is not None for ref in budget.refs),
                caveat='An active failure traceback may retain Context wrappers; process termination is a separate observation.'))
        LOCK.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--reference', action='store_true')
    group.add_argument('--capacity', action='store_true')
    parser.add_argument('--execute', action='store_true', help='Only after explicit root zero-step allocation')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--runner', type=Path)
    parser.add_argument('--runner-sha256')
    args = parser.parse_args()
    prepared, dynamic, oracles, sources = prepare()
    if not args.execute:
        print(json.dumps(prepared, indent=2, allow_nan=False)); return
    require(args.reference or args.capacity, 'Explicit reference or capacity mode required')
    require(args.output is not None, 'Execution needs a fresh output path')
    report = execute('reference' if args.reference else 'capacity', prepared, dynamic, oracles, sources,
                     args.output.resolve(), args.runner, args.runner_sha256)
    print(json.dumps({k:report[k] for k in ('status','mode','Context_attempts','max_simultaneously_live','MD_steps')}, indent=2))


if __name__ == '__main__':
    main()
