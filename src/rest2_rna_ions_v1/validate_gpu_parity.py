"""Two fixed-native OpenCL parity cases; preparation only unless --execute.

Reuses completed dynamic capacity snapshots; creates no new dynamic Context.
Exactly two fixed Context attempts, at most one live, four full queries, zero MD.
Never execute before the complete capacity report and observed process exit 0.
"""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_static as static

STATIC_SHA = '2d8d072c27a9cf0c4feeb9f84ea44e20a81642f9470dbfccab21998e8400957d'
RUNNER_SHA = '25fc9e940f4e6ce094ff95f7da38e0668207d1d8bb06e119cb31b6df7b64e15f'
REFERENCE_SHA = 'aa0e2277e4920f81eeb133c97c8b0eb4649477c6863f71c43d57a3187e158097'
PASS = 'PASS_TWO_FIXED_NATIVE_OPENCL_REST2_PARITY_ZERO_MD'
LOCK = HERE/'GPU_PARITY_EXECUTION.lock'
E_ATOL, E_RTOL = .01, 1e-7
F_ATOL, F_RTOL = .002, 5e-7
CASES = (('A', 1, 1.), ('H_D', 14, 310.15/600.))
require, sha, new_json = static.require, static.sha, static.new_json


def prepare():
    require(sha(static.__file__) == STATIC_SHA, 'Frozen static helper changed')
    require(sha(HERE/'run.py') == RUNNER_SHA, 'Capacity producer changed')
    base, dynamic, oracles, sources = static.prepare()
    pins = dict(base['source_and_code_sha256'])
    pins[str(Path(__file__).resolve())] = sha(__file__)
    pins[str(HERE/'run.py')] = RUNNER_SHA
    report = dict(status='PREPARED_TWO_FIXED_GPU_PARITY_CASES_ZERO_CONTEXTS_ZERO_MD',
        source_and_code_sha256=pins, dynamic_system_sha256=base['dynamic_system_sha256'],
        cases=[dict(source=s, capacity_resident_id=r, lambda_value=lam,
                    fixed_system_sha256=hashlib.sha256(static.xml(oracles[lam]).encode()).hexdigest())
               for s, r, lam in CASES],
        budgets=dict(Context_attempts=2, maximum_simultaneously_live=1, full_state_energy_force_queries=4,
                     MD_steps=0, projections=0, minimizations=0, velocity_draws=0, checkpoint_loads=0),
        tolerances=dict(energy_absolute_kJ_mol=E_ATOL, energy_relative=E_RTOL,
                        force_component_absolute_kJ_mol_nm=F_ATOL, force_component_relative=F_RTOL,
                        state_and_metadata='Exact post-warmup state and complete metadata agreement precede E/F comparison'),
        fixed_oracle='Frozen validate_static.fixed_oracle: independent native q/epsilon/exception/torsion parameter edits.',
        scope='Prepared code only; limited actual-backend implementation verification, not equilibrium or precision admission.')
    return report, oracles, sources


def bound_report(path, digest, status):
    path = path.resolve()
    require(sha(path) == digest, 'Changed explicitly bound report')
    report = json.loads(path.read_text())
    require(report['status'] == status and report['MD_steps'] == 0 and
            report['Context_wrappers_alive_after_disposal'] == 0, 'Incomplete/unpassed zero-step cohort')
    require(not (path.parent/'failure.json').exists(), 'Bound cohort also reports failure')
    for name, expected in report['source_and_code_sha256'].items():
        require(sha(name) == expected, 'Bound engine-check dependency changed: '+name)
    return report


def bind_capacity(capacity_path, capacity_hash, reference_path, reference_hash, prepared):
    require(capacity_path.resolve() == HERE/'actual_capacity_v1/report.json', 'Use the declared completed capacity cohort')
    require(reference_path.resolve() == HERE/'actual_static_v1/report.json' and reference_hash == REFERENCE_SHA,
            'Use the independently reviewed twelve-Context Reference cohort')
    cap = bound_report(capacity_path, capacity_hash, static.CAPACITY_PASS)
    ref = bound_report(reference_path, reference_hash, static.REFERENCE_PASS)
    require(cap['Context_attempts'] == 14 and cap['max_simultaneously_live'] == 14 and
            len(cap['vector_timings_seconds']) == 14 and cap['post_warmup_x_v_box_exactly_preserved'], 'Wrong capacity allocation/result')
    require(ref['Context_attempts'] == 12 and ref['max_simultaneously_live'] <= 2 and len(ref['comparisons']) == 9 and
            all(x['passes'] and x['parameter_restoration'] and x['post_warmup_state_unchanged'] for x in ref['comparisons']),
            'Incomplete Reference comparisons')
    require(cap['capture_kernel_sha256'] == RUNNER_SHA and cap['dynamic_system_sha256'] == ref['dynamic_system_sha256'] ==
            prepared['dynamic_system_sha256'], 'Backend checks use different model/kernel')
    snapshots, selected_hashes = {}, {}
    for source, resident, lam in CASES:
        folder = capacity_path.parent/f'resident_{resident:02d}'
        names = ['post_warmup_full.npz', 'post_warmup_full.json', 'context_metadata.json', 'warmup.json']
        for name in names:
            path = (folder/name).resolve(); expected = cap['artifact_sha256'][str(path)]
            require(sha(path) == expected, 'Changed dynamic capacity snapshot/metadata')
            selected_hashes[str(path)] = expected
        warm = json.loads((folder/'warmup.json').read_text())
        raw = json.loads((folder/'post_warmup_full.json').read_text())
        meta = json.loads((folder/'context_metadata.json').read_text())
        with np.load(folder/'post_warmup_full.npz', allow_pickle=False) as data:
            arrays = {key:data[key].copy() for key in data.files}
        require(set(arrays) == {'xyz_nm','velocities_nm_ps','box_nm','forces_kJ_mol_nm'} and
                all(np.isfinite(v).all() for v in arrays.values()), 'Invalid saved capacity arrays')
        require(arrays['xyz_nm'].shape == arrays['velocities_nm_ps'].shape == arrays['forces_kJ_mol_nm'].shape == (5596,3)
                and arrays['box_nm'].shape == (3,3), 'Capacity shape mismatch')
        require(warm['source'] == source and warm['lambda_value'] == lam and cap['label_lambdas'][resident-1] == lam,
                'Capacity source/lambda mismatch')
        require(warm['actual_parameters'] == static.tempering.parameters(lam), 'Capacity globals differ')
        require(raw['step'] == 0 and float(raw['time_ps_repr']) == 0, 'Capacity clock is not zero')
        require(meta == cap['context_metadata'][resident-1], 'Capacity metadata receipt differs')
        energy = float(raw['potential_kJ_mol_repr'])
        require(np.isfinite(energy) and energy == warm['energy_kJ_mol'], 'Invalid capacity energy receipt')
        snapshots[resident] = dict(arrays=arrays, energy=energy, metadata=meta, parameters=raw['actual_parameters'])
    return snapshots, dict(capacity_report=str(capacity_path.resolve()), capacity_report_sha256=capacity_hash,
                          reference_report=str(reference_path.resolve()), reference_report_sha256=reference_hash,
                          compared_capacity_artifacts_sha256=selected_hashes)


def compare_one(case, oracle, source, saved, output, budget, query_count):
    name, resident, lam = case
    folder = output/f'case_{resident:02d}'; folder.mkdir()
    context = integrator = None
    try:
        context, integrator = budget.create(oracle, 'OpenCL', {'Precision':'mixed'}, folder)
        meta = static.metadata(context, oracle, integrator, folder/'context_metadata.json', gpu=True)
        require(meta == saved['metadata'], 'Fixed and dynamic complete platform/PME metadata differ')
        static.initialize(context, source)
        require(query_count[0] < 4, 'Full query budget exceeded'); query_count[0] += 1
        warm, warm_energy = static.snapshot(context, folder/'warmup_full')
        static.unchanged(warm, saved['arrays'])
        require(query_count[0] < 4, 'Full query budget exceeded'); query_count[0] += 1
        fixed, energy = static.snapshot(context, folder/'comparison_full')
        static.unchanged(fixed, warm); static.unchanged(fixed, saved['arrays'])
        # Native fixed Systems have no REST globals; all other Context globals match.
        fixed_params = json.loads((folder/'comparison_full.json').read_text())['actual_parameters']
        expected_params = {k:v for k,v in saved['parameters'].items() if k not in static.tempering.NAMES}
        require(fixed_params == expected_params, 'Common target/barostat parameters differ')
        delta = fixed['forces_kJ_mol_nm']-saved['arrays']['forces_kJ_mol_nm']
        limit = F_ATOL+F_RTOL*np.maximum(np.abs(fixed['forces_kJ_mol_nm']), np.abs(saved['arrays']['forces_kJ_mol_nm']))
        eerror = abs(energy-saved['energy']); elimit = E_ATOL+E_RTOL*max(abs(energy), abs(saved['energy']))
        ratio = np.abs(delta)/limit; index = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        with (folder/'force_difference.npz').open('xb') as handle:
            np.savez_compressed(handle, fixed_minus_dynamic_forces_kJ_mol_nm=delta, component_tolerance_kJ_mol_nm=limit)
        row = dict(source=name, capacity_resident_id=resident, lambda_value=lam, fixed_energy_kJ_mol=energy,
            fixed_warmup_energy_kJ_mol=warm_energy, dynamic_capacity_energy_kJ_mol=saved['energy'],
            energy_absolute_error_kJ_mol=eerror, energy_limit_kJ_mol=elimit,
            force_component_max_absolute_error_kJ_mol_nm=float(np.abs(delta).max()),
            force_component_rms_error_kJ_mol_nm=float(np.sqrt(np.mean(delta*delta))),
            maximum_force_tolerance_ratio=float(ratio.max()), maximum_ratio_particle_component=[int(v) for v in index],
            exact_post_warmup_x_v_box=True, exact_platform_PME_metadata=True, zero_time_and_steps=True,
            common_context_parameters_equal=True, passes=bool(eerror <= elimit and np.all(ratio <= 1.)))
        new_json(folder/'comparison.json', row)
        require(row['passes'], 'Actual-backend fixed-native parity exceeds prospective tolerance')
        return row
    finally:
        context = integrator = None; gc.collect()


def execute(prepared, oracles, sources, args):
    require(args.capacity_report and args.capacity_report_sha256 and args.reference_report and args.reference_report_sha256,
            'Both complete reports need explicit paths and hashes')
    snapshots, binding = bind_capacity(args.capacity_report, args.capacity_report_sha256,
                                      args.reference_report, args.reference_report_sha256, prepared)
    output = args.output.resolve()
    require(output.parent == HERE and not output.exists() and not static.all_locks(), 'Fresh exclusive output required')
    output.mkdir(); new_json(LOCK, dict(output=str(output), Context_attempts_limit=2, MD_steps=0))
    budget = static.ContextBudget(2, 1, output); queries = [0]; completed = False
    try:
        new_json(output/'prepared.json', prepared); new_json(output/'bindings.json', binding)
        rows = [compare_one(case, oracles[case[2]], sources[case[0]], snapshots[case[1]], output, budget, queries)
                for case in CASES]
        gc.collect(); alive = sum(ref() is not None for ref in budget.refs)
        require(budget.attempts == 2 and budget.max_live == 1 and queries[0] == 4 and alive == 0, 'Incomplete parity cohort/disposal')
        new_json(output/'disposal.json', dict(completed=True, constructed_wrappers=2, wrappers_still_alive=0))
        result = dict(status=PASS, created_utc=datetime.now(timezone.utc).isoformat(), comparisons=rows,
            Context_attempts=2, max_simultaneously_live=1, full_state_energy_force_queries=4, MD_steps=0,
            Context_wrappers_alive_after_disposal=0, source_and_code_sha256=prepared['source_and_code_sha256'],
            dynamic_system_sha256=prepared['dynamic_system_sha256'], tolerances=prepared['tolerances'], **binding,
            scope='Limited actual-backend implementation parity only; not sampling, equilibrium or a broad precision admission.')
        result['artifact_sha256'] = {str(p):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}
        new_json(output/'report.json', result); completed = True
        return result
    except BaseException as error:
        new_json(output/'failure.json', dict(status='FAILED_GPU_PARITY_NO_AUTOMATIC_RETRY', error=repr(error),
            traceback=traceback.format_exc(), Context_attempts=budget.attempts, max_simultaneously_live=budget.max_live,
            full_queries_attempted=queries[0], MD_steps=0, raw_results_retained=True))
        raise
    finally:
        gc.collect()
        if not (output/'disposal.json').exists():
            new_json(output/'disposal.json', dict(completed=completed, constructed_wrappers=len(budget.refs),
                wrappers_still_alive=sum(ref() is not None for ref in budget.refs),
                caveat='Active exception traceback may retain wrappers; process termination is a separate observation.'))
        LOCK.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepare-output', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--capacity-report', type=Path)
    parser.add_argument('--capacity-report-sha256')
    parser.add_argument('--reference-report', type=Path)
    parser.add_argument('--reference-report-sha256')
    args = parser.parse_args()
    prepared, oracles, sources = prepare()
    if not args.execute:
        if args.prepare_output:
            folder = args.prepare_output.resolve()
            require(folder.parent == HERE and not folder.exists(), 'Fresh preparation folder required')
            folder.mkdir(); new_json(folder/'prepared.json', prepared)
        print(json.dumps(prepared, indent=2)); return
    require(args.output is not None and args.prepare_output is None, 'Execution requires only a fresh actual output path')
    result = execute(prepared, oracles, sources, args)
    print(json.dumps({k:result[k] for k in ('status','Context_attempts','max_simultaneously_live','full_state_energy_force_queries','MD_steps')}, indent=2))


if __name__ == '__main__':
    main()
