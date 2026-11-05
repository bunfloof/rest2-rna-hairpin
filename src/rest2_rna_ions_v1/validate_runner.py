"""Context-free behavioral checks of the prospective REST2 runner."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import numpy as np
from openmm import unit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rest2_rna_ions_v1 import run, tempering


class FakeState:
    def __init__(self, time): self.time = time
    def getTime(self): return self.time * unit.picosecond


class FakeContext:
    def __init__(self, lam):
        self.parameters = tempering.parameters(lam)
        self.arrays = dict(xyz_nm=np.arange(9, dtype=np.float64).reshape(3, 3),
                          velocities_nm_ps=np.zeros((3, 3)), box_nm=np.eye(3) * 3)
        self.time, self.step, self.writes, self.fail_once = 201., 201000, 0, None
    def getParameter(self, name): return self.parameters[name]
    def setParameter(self, name, value):
        self.writes += 1
        if self.fail_once == (name, value):
            self.fail_once = None
            raise RuntimeError('Injected parameter-write failure')
        self.parameters[name] = value
    def getStepCount(self): return self.step


def read_state(context):
    return FakeState(context.time), {k: v.copy() for k, v in context.arrays.items()}


def read_identity(context):
    state, arrays = read_state(context)
    return run.identity(context, state, arrays)


def raises(function, expected):
    try:
        function()
    except expected:
        return
    raise AssertionError('Expected exception was not raised')


def check():
    checks = []
    labs = run.labels()
    assert len(labs) == 14 and labs[0]['lambda'] == 1 and math.isclose(labs[-1]['lambda'], 310.15 / 600, abs_tol=1e-15)
    assert run.EDGES == [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]
    target = labs[-1]['lambda']
    assert run.preparation_lambda(0, target) == run.preparation_lambda(19500, target) == run.preparation_lambda(20000, target) == 1.
    assert math.isclose(run.preparation_lambda(60000, target), (1 + target) / 2)
    assert run.preparation_lambda(100000, target) == run.preparation_lambda(199500, target) == target
    assert run.interval_spec(1, 14, 199500, 14, 0, labs)['phase'] == 'preparation'
    first = run.interval_spec(1, 14, 200000, 14, 0, labs)
    assert first['phase'] == 'stationary' and first['elapsed_time_ps'] == 200.5 and first['lambda_value'] == target
    assert run.seed_spec(1, 1) == dict(barostat=20291011, integrator=20291012, velocity=20291013)
    raises(lambda: run.preparation_lambda(200000, target), ValueError)
    checks.append('prospective_ladder_ramp_phase_edges_and_new_seed_namespace')

    # A genuine ramp lambda, not any fixed label, must be restored bit-for-bit.
    ramp = run.preparation_lambda(61500, target)
    context = FakeContext(ramp)
    original = context.parameters.copy()
    query_count = []
    def energy(c):
        query_count.append(c.parameters.copy())
        return 10 * (1 + c.parameters[tempering.LAMBDA])
    audit = run.direct_energy_vector(context, labs, ramp, state_reader=read_state, energy_reader=energy)
    assert len(query_count) == 14 and context.parameters == original
    assert audit['actual_query_parameters'] == [tempering.parameters(x['lambda']) for x in labs]
    assert audit['U_k_kJ_mol'] == [10 * x['lambda'] for x in labs]
    assert audit['state_identity'] == audit['final_state_identity'] == read_identity(context)
    assert audit['full_state_exactly_unchanged']
    checks.append('direct_14_total_queries_and_exact_nonladder_ramp_restoration')

    context = FakeContext(ramp)
    partial = {}
    calls = []
    def fail_energy(c):
        calls.append(None)
        if len(calls) == 5: raise RuntimeError('Injected energy-query failure')
        return 1.
    raises(lambda: run.direct_energy_vector(context, labs, ramp, state_reader=read_state,
        energy_reader=fail_energy, audit=partial), RuntimeError)
    assert len(calls) == 5 and len(partial['U_k_kJ_mol']) == 4 and context.parameters == original
    checks.append('failed_energy_query_restores_actual_ramp_and_retains_partial_probe')

    context = FakeContext(ramp)
    def mutate(c):
        c.arrays['xyz_nm'][0, 0] += 1
        return 1.
    raises(lambda: run.direct_energy_vector(context, labs, ramp, state_reader=read_state, energy_reader=mutate), ValueError)
    assert context.parameters == original
    checks.append('direct_vector_rejects_full_configuration_change')

    def pair_case(accept, fail_second=False, stale=False):
        left, right = FakeContext(labs[0]['lambda']), FakeContext(labs[1]['lambda'])
        energies = [[0.] * 14 for _ in range(14)]
        if accept:
            energies[0][0], energies[1][1] = 10., 10.
        else:
            energies[0][1], energies[1][0] = 1e6, 1e6
        caches = [dict(U_k_kJ_mol=e, energy_vector_sha256='fake_' + str(i),
                       state_identity=read_identity(left if i == 0 else right)) for i, e in enumerate(energies)]
        permutation = list(range(1, 15))
        rng = np.random.Generator(np.random.PCG64(20291999))
        control = np.random.Generator(np.random.PCG64(20291999))
        pending, writes = {}, []
        if fail_second:
            right.fail_once = (tempering.LAMBDA, tempering.parameters(labs[0]['lambda'])[tempering.LAMBDA])
        if stale:
            right.step += 1
        function = lambda: run.attempt_exchange(left, right, 0, 1, 1, 2, permutation, caches, labs, rng, pending,
            lambda: writes.append(copy.deepcopy(pending)), identity_reader=read_identity)
        if stale:
            raises(function, ValueError)
            assert rng.bit_generator.state == control.bit_generator.state and not writes
        elif fail_second:
            raises(function, RuntimeError)
            control.random()
            assert rng.bit_generator.state == control.bit_generator.state and len(writes) == 1
            assert permutation == list(range(1, 15)) and pending['pair_writes_completed'] == [True, False]
            assert left.parameters == right.parameters == tempering.parameters(labs[1]['lambda'])
        else:
            after = function()
            control.random()
            assert rng.bit_generator.state == control.bit_generator.state and len(writes) == 1
            assert pending['accepted'] == accept and pending['full_pair_states_exactly_unchanged']
            assert permutation == list(range(1, 15))
            assert after == ([2, 1] + list(range(3, 15)) if accept else permutation)
            assert left.parameters == tempering.parameters(labs[1 if accept else 0]['lambda'])
            assert right.parameters == tempering.parameters(labs[0 if accept else 1]['lambda'])
            if not accept: assert left.writes == right.writes == 0
    pair_case(True)
    pair_case(False)
    pair_case(True, stale=True)
    pair_case(True, fail_second=True)
    checks.extend(['accepted_and_rejected_total_energy_pairs_one_draw_one_pending_write',
                   'stale_cache_clock_rejected_before_draw_or_parameter_write',
                   'partial_pair_write_aborts_without_committing_mapping_or_retry'])
    assert run.log_acceptance(run.BETA, 10, 0, 0, 10) == 0
    assert run.log_acceptance(run.BETA, 0, 10, 10, 0) < 0
    raises(lambda: run.log_acceptance(run.BETA, 0, math.nan, 0, 0), ValueError)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = check()
    report = dict(status='PASS_PROSPECTIVE_REST2_RUNNER_CHECKS_NO_CONTEXT', Context_attempts=0, MD_steps=0,
                  producer_sha256=run.sha(run.__file__), prepared_sha256=run.sha(run.PREPARED), checks=checks,
                  source_and_code_sha256={str(Path(p).resolve()): run.sha(p) for p in (__file__, run.__file__, tempering.__file__)})
    run.new(args.output, run.encoded(report))
    print(json.dumps(dict(status=report['status'], checks=len(checks), output=str(args.output), sha256=run.sha(args.output))))


if __name__ == '__main__':
    main()
