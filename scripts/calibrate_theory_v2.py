"""Calibrate missing-edge energy from frozen Phase 1 teachers on a fixed healthy state bank."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from dexcollab.algos.sac_her import load_actor_checkpoint
from dexcollab.envs.inspect_model import AGENTS
from dexcollab.envs.shadow_hand_spec import ShadowHandSpec
from dexcollab.utils.theory import (
    _verify,
    calibrate,
    compute_jacobian_coupling,
    missing_edge_cut_energy,
    select_jacobian_mst,
)

TOPOLOGIES = ('full_graph', 'palm_star', 'thumb_star', 'adjacent_chain', 'no_comm')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate_task(manifest_path, b5, spec):
    manifest = json.loads(manifest_path.read_text())
    teachers = sorted(
        (r for r in manifest['runs'] if r['model'] == 'monolithic_mlp'
         and r['obs_regime'] == 'shared' and not r['mask_touch']),
        key=lambda r: r['seed'],
    )
    if [r['seed'] for r in teachers] != [42, 43, 44]:
        raise ValueError('Expected the three completed shared/native Phase 1 teachers')
    banks = []
    for run in teachers:
        if run['status'] != 'complete':
            raise ValueError('Teacher training incomplete')
        for key in ('checkpoint', 'trajectories'):
            _verify(run[key], run[key + '_sha256'])
        with np.load(run['trajectories']) as data:
            banks.append(tuple(data[k].copy() for k in ('observations', 'achieved', 'desired')))
    # Every teacher sees identical raw states; neither B5 nor fault episodes select the graph.
    obs, achieved, desired = (np.concatenate([b[k] for b in banks]) for k in range(3))
    times = [0, 25, 50, 75, 99]
    measurements = []
    for teacher_index, run in enumerate(teachers):
        policy, _ = load_actor_checkpoint(run['checkpoint'], expected_progress=(1000000, 123800))
        coupling = compute_jacobian_coupling(
            policy, spec, obs, achieved, desired, times=times, topology='monolithic_mlp'
        )
        measurements.append({
            'seed': run['seed'], 'checkpoint': run['checkpoint'],
            'checkpoint_sha256': run['checkpoint_sha256'], 'coupling': coupling,
            'own_training_trajectory_coupling': compute_jacobian_coupling(
                policy, spec, *banks[teacher_index], times=times, topology='monolithic_mlp'
            ),
        })
    # Pool squared norms, not their square roots: M^2 = E over teacher seed and paired states.
    matrix = np.sqrt(np.mean([
        np.square(r['coupling']['private_rms_frobenius']) for r in measurements
    ], axis=0))
    mean_matrix = np.mean([
        r['coupling']['private_mean_frobenius'] for r in measurements
    ], axis=0)
    comparisons = []
    for topology in TOPOLOGIES:
        outcomes = sorted((r for r in b5['runs'] if r['task'] == manifest['task']
                           and r['model'] == topology and r['obs_regime'] == 'shared'
                           and not r['mask_touch']), key=lambda r: r['seed'])
        if [r['seed'] for r in outcomes] != [42, 43, 44]:
            raise ValueError('Missing B5 topology outcomes')
        comparisons.append({
            'topology': topology, **missing_edge_cut_energy(matrix, topology),
            'b5_success_per_seed': [r['success_rate'] for r in outcomes],
            'b5_success_mean': float(np.mean([r['success_rate'] for r in outcomes])),
            'cut_l2_per_teacher_seed': [missing_edge_cut_energy(
                r['coupling']['private_rms_frobenius'], topology)['l2'] for r in measurements],
        })
    # Sensitivity analysis preserves the original Phase 1 mean-norm convention.
    # This is not the primary squared-energy estimator and cannot select T2 edges.
    sensitivity = {}
    for label, alternative in (
        ('paired_states_mean_norm', mean_matrix),
        ('own_training_states_mean_norm', np.mean([
            r['own_training_trajectory_coupling']['private_mean_frobenius']
            for r in measurements], axis=0)),
    ):
        alt_cuts = [missing_edge_cut_energy(alternative, name) for name in TOPOLOGIES]
        sensitivity[label] = {
            'matrix': alternative.tolist(),
            'cuts': [dict(topology=name, **cut) for name, cut in zip(TOPOLOGIES, alt_cuts)],
            'rho_cut_l2_vs_success': float(spearmanr(
                [r['l2'] for r in alt_cuts], [r['b5_success_mean'] for r in comparisons]).statistic),
            'mst_edges': select_jacobian_mst(alternative),
        }
    edges = select_jacobian_mst(matrix)
    success = [r['b5_success_mean'] for r in comparisons]
    correlations = {}
    for key in ('l2', 'l1'):
        rho, p = spearmanr([r[key] for r in comparisons], success)
        correlations[key] = {'rho_cut_vs_success': float(rho), 'asymptotic_p': float(p),
                             'n_topologies': len(comparisons),
                             'caveat': 'Descriptive post-hoc association; five dependent graphs.'}
    pairs = sorted(({'edge': [i, j], 'nodes': [AGENTS[i], AGENTS[j]],
                     'bidirectional_energy': float(matrix[i, j]**2 + matrix[j, i]**2)}
                    for i in range(6) for j in range(i + 1, 6)),
                   key=lambda row: (-row['bidirectional_energy'], row['edge']))
    return {
        'task': manifest['task'], 'manifest': str(manifest_path),
        'manifest_sha256': digest(manifest_path),
        'trajectory_sources': [{k: r[k] for k in
                                ('seed', 'trajectories', 'trajectories_sha256')} for r in teachers],
        'episodes_in_shared_bank': len(obs), 'times': times,
        'frames_per_teacher': len(obs) * len(times),
        'teachers': measurements, 'coupling_matrix_rms': matrix.tolist(),
        'coupling_matrix_mean': mean_matrix.tolist(), 'phase1_topologies': comparisons,
        'spearman': correlations, 'edge_energy_descending': pairs,
        'aggregation_sensitivity_not_used_for_selection': sensitivity,
        'jacobian_mst': {'edges': edges, 'named_edges': [[AGENTS[i], AGENTS[j]] for i, j in edges],
                         **missing_edge_cut_energy(matrix, edges),
                         'undirected_edges': len(edges), 'scalars_per_step': 2 * len(edges) * 16},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/logs/t1_jacobian_topology.json'))
    parser.add_argument('--probe-output', type=Path, default=Path('results/logs/t1_contact_probe.json'))
    parser.add_argument('--overwrite', action='store_true', help='Replace only the named t1 outputs')
    args = parser.parse_args()
    if any(not p.name.startswith('t1_') or (p.exists() and not args.overwrite) for p in (args.output, args.probe_output)):
        raise ValueError('Use fresh t1_ output files; archived results cannot be overwritten')
    torch.set_num_threads(1)
    spec = ShadowHandSpec.load()
    b5_path = Path('results/logs/b5_reevaluation.json')
    b5 = json.loads(b5_path.read_text())
    report = {
        'base_commit': '28b15f5', 'node_order': AGENTS, 'device': 'cpu',
        'new_environment_steps': 0, 'inherited_teacher_training_steps': 6000000,
        'control_hz': 25, 'axes': ['action recipient', 'private observation source'],
        'coupling_definition': 'M_ij=sqrt(mean over 3 teachers and fixed paired states of ||J_ij||F^2)',
        'jacobian_coordinates': 'post-tanh deterministic action / frozen teacher training SD before clipping',
        'state_bank': 'Union of final 16 healthy training episodes of each teacher; identical for all three teachers',
        'selection': 'Maximum spanning tree uses only healthy teacher training states and weights; B5 is descriptive validation',
        'b5_source': str(b5_path), 'b5_sha256': digest(b5_path),
        'tasks': {},
    }
    for key, path in (('BlockRotateZ', 'results/logs/b3_matrix.json'),
                      ('EggRotate', 'results/logs/b4_egg_matrix.json')):
        report['tasks'][key] = calibrate_task(Path(path), b5, spec)
        row = report['tasks'][key]
        print(key, row['spearman'], row['jacobian_mst'], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    probes = calibrate(Path('results/logs/b3_matrix.json'))
    probes['probe_feature_clip_training_sd'] = 5
    probes['probe_fit'] = 'Training-fold scaling, +/-5 clipping, then training-fold centering with intercept'
    args.probe_output.write_text(json.dumps(probes, indent=2, allow_nan=False) + '\n')
    print('Recalibrated all 51 Phase 1 Block tactile probes without replacing B4 logs.', flush=True)


if __name__ == '__main__':
    main()
