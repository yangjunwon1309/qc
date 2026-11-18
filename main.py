import glob, tqdm, wandb, os, json, random, time, jax, hashlib
from pathlib import Path
from absl import app, flags
from ml_collections import config_flags
from log_utils import setup_wandb, get_exp_name, get_flag_dict, CsvLogger

from envs.env_utils import make_env_and_datasets
from envs.ogbench_utils import make_ogbench_env_and_datasets
from envs.robomimic_utils import is_robomimic_env

from utils.flax_utils import save_agent
from utils.datasets import Dataset, ReplayBuffer

from evaluation import evaluate
from agents import agents
import numpy as np

if 'CUDA_VISIBLE_DEVICES' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['CUDA_VISIBLE_DEVICES']
    os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ['CUDA_VISIBLE_DEVICES']

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-triple-play-singletask-task2-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('graph_targets', None, 'GraphCritic targets.npz/JSON pair for offline graph-critic training.')
flags.DEFINE_string('graph_target_values', None, 'Optional row-aligned float32 .npy target values to mmap during training.')
flags.DEFINE_string('graph_dataset_id', None, 'Expected dataset ID recorded in the graph target metadata.')
flags.DEFINE_string('graph_expected_hash', None, 'Expected graph hash recorded by the target artifact.')
flags.DEFINE_string('graph_target_provenance', None, 'Resolved provenance of graph targets; populated from target JSON.')
flags.DEFINE_string('bc_weights', None, 'Row-aligned float32 BC sample weights (.npy) for graph_adv mode.')
flags.DEFINE_string('bc_weight_expected_hash', None, 'Expected SHA256 content hash for BC weights.')
flags.DEFINE_string('bc_weight_dataset_id', None, 'Expected robomimic dataset ID for BC weights.')
flags.DEFINE_string('contrast_pairs', None, 'Manifest for row-aligned graph critic contrast pairs.')
flags.DEFINE_string('contrast_pair_expected_hash', None, 'Expected aggregate contrast-pair content hash.')
flags.DEFINE_string('contrast_pair_dataset_id', None, 'Expected robomimic dataset ID for contrast pairs.')
flags.DEFINE_string('contrast_pair_graph_hash', None, 'Expected graph hash for contrast pair targets.')
flags.DEFINE_string('direct_q_config', None, 'direct graph-Q scorer JSON configuration.')
flags.DEFINE_bool('eval_bc_also', False, 'Evaluate the same actor checkpoint with one unscored BC proposal.')
flags.DEFINE_string('robomimic_absolute_actions', None, 'Optional v2.0m normalized absolute-pose action .npy memmap.')
flags.DEFINE_string('robomimic_action_metadata', None, 'Metadata JSON for the v2.0m absolute-pose action array.')
flags.DEFINE_bool('robomimic_two_frame_history', False, 'Use [obs_(t-1), obs_t] for robomimic actor and critic inputs.')
flags.DEFINE_string('robomimic_observations', None, 'Optional row-aligned v2.0m reconstructed observation .npy memmap.')
flags.DEFINE_string('robomimic_next_observations', None, 'Optional row-aligned v2.0m reconstructed next-observation .npy memmap.')
flags.DEFINE_string('robomimic_observation_metadata', None, 'Metadata JSON for v2.0m reconstructed observation memmaps.')
flags.DEFINE_bool('robomimic_canonicalize_relative_pose', False, 'Rebuild hand-relative pose from EEF and object world poses in v2.0m inputs.')
flags.DEFINE_integer('robomimic_holdout_better_demos', 0, 'Exclude this many seed-0 sampled better demos from offline sequence starts.')
flags.DEFINE_integer('eval_reset_seed_start', -1, 'If nonnegative, reset evaluation episode i with seed start+i.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of online steps.')
flags.DEFINE_integer('online_steps', 1000000, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', -1, 'Save interval.')
flags.DEFINE_integer('start_training', 5000, 'when does training start')

flags.DEFINE_integer('utd_ratio', 1, "update to data ratio")

flags.DEFINE_float('discount', 0.99, 'discount factor')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

config_flags.DEFINE_config_file('agent', 'agents/acfql.py', lock_config=False)

flags.DEFINE_float('dataset_proportion', 1.0, "Proportion of the dataset to use")
flags.DEFINE_integer('dataset_replace_interval', 1000, 'Dataset replace interval, used for large datasets because of memory constraints')
flags.DEFINE_string('ogbench_dataset_dir', None, 'OGBench dataset directory')
flags.DEFINE_string('ogbench_dataset_path', None, 'Fixed OGBench training NPZ; requires adjacent -val.npz')

flags.DEFINE_integer('horizon_length', 5, 'action chunking length.')
flags.DEFINE_bool('sparse', False, "make the task sparse reward")

flags.DEFINE_bool('save_all_online_states', False, "save all trajectories to npy")


def _qc_chunk_valid(terminals, horizon):
    """Return QC's start-row validity for its `valid[..., -1]` chunk mask."""
    terminals = np.asarray(terminals, dtype=np.bool_)
    n_rows = terminals.size
    valid = np.zeros(n_rows, dtype=np.bool_)
    n_starts = max(0, n_rows - horizon + 1)
    if n_starts == 0:
        return valid
    prefix = np.r_[0, np.cumsum(terminals, dtype=np.int64)]
    starts = np.arange(n_starts)
    # A terminal on the last row of the chunk is valid; only an earlier
    # terminal invalidates the endpoint used by QC's critic loss.
    valid[:n_starts] = (prefix[starts + horizon - 1] - prefix[starts]) == 0
    return valid


def _load_graph_target_provenance(target_path):
    """Read target provenance; legacy target files are treated as learned."""
    if target_path is None:
        return {'kind': 'learned'}
    metadata_path = Path(target_path).with_suffix('.json')
    try:
        metadata = json.loads(metadata_path.read_text())
    except FileNotFoundError:
        # load_targets will report a missing JSON artifact after environment setup.
        return {'kind': 'learned'}
    provenance = metadata.get('target_provenance')
    if provenance is None:
        return {'kind': 'learned'}
    if not isinstance(provenance, dict):
        raise ValueError('target_provenance must be a JSON object')
    kind = provenance.get('kind')
    if kind == 'learned':
        return {'kind': 'learned'}
    if kind == 'oracle_upper_bound':
        oracle_np_max = provenance.get('oracle_np_max')
        if isinstance(oracle_np_max, bool) or not isinstance(oracle_np_max, int) or oracle_np_max < 0:
            raise ValueError('oracle_upper_bound provenance requires a non-negative integer oracle_np_max')
        return {'kind': kind, 'oracle_np_max': oracle_np_max}
    raise ValueError(f'unsupported graph target provenance kind: {kind!r}')


def _validate_oracle_run_group(provenance, run_group):
    if provenance.get('kind') == 'oracle_upper_bound' and 'oracle' not in str(run_group).lower():
        raise ValueError(
            'oracle_upper_bound targets require --run_group to contain the word "oracle"'
        )


def _provenance_csv_value(provenance):
    if provenance.get('kind') == 'oracle_upper_bound':
        return f"oracle_upper_bound|oracle_np_max={provenance['oracle_np_max']}"
    return 'learned'


def _validate_graph_expected_hash(targets, expected_graph_hash):
    if expected_graph_hash is not None and targets.graph_hash != expected_graph_hash:
        raise ValueError('loaded graph target hash does not match --graph_expected_hash')


def _array_content_sha256(array):
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode() + b'\0')
    digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode() + b'\0')
    contiguous = np.ascontiguousarray(value)
    digest.update(memoryview(contiguous).cast('B'))
    return digest.hexdigest()


def _robomimic_training_starts(env_name, holdout_count, seed, horizon):
    """Return sequence starts outside a deterministic better-demo holdout."""
    if holdout_count <= 0:
        return None, None
    if not is_robomimic_env(env_name):
        raise ValueError('--robomimic_holdout_better_demos is only valid for robomimic datasets')
    import h5py
    from envs.robomimic_utils import _check_dataset_exists

    dataset_path = Path(_check_dataset_exists(env_name))
    with h5py.File(dataset_path, 'r') as source:
        names = sorted(source['data'].keys(), key=lambda name: int(name.removeprefix('demo_')))
        better = [
            value.decode('utf-8') if isinstance(value, bytes) else str(value)
            for value in source['mask/better'][:]
        ]
        better = sorted(better, key=lambda name: int(name.removeprefix('demo_')))
        if holdout_count >= len(better):
            raise ValueError('better-demo holdout must be smaller than the better-demo pool')
        rng = np.random.default_rng(seed)
        selected = sorted(rng.choice(better, size=holdout_count, replace=False).tolist(),
                          key=lambda name: int(name.removeprefix('demo_')))
        heldout = set(selected)
        row_count = sum(len(source[f'data/{name}/actions']) for name in names)
        starts = []
        rows = []
        cursor = 0
        for name in names:
            length = len(source[f'data/{name}/actions'])
            lo, hi = cursor, cursor + length
            if name not in heldout:
                stop = min(hi, row_count - horizon + 1)
                if stop > lo:
                    starts.extend(range(lo, stop))
            rows.append({'demo': name, 'row_start': lo, 'row_stop': hi,
                         'held_out': name in heldout, 'frames': length})
            cursor = hi
    metadata = {
        'schema_version': 'qc_robomimic_demo_holdout_v1',
        'dataset_path': str(dataset_path.resolve()),
        'seed': int(seed),
        'selection': 'numpy.default_rng(seed).choice(mask/better, without replacement)',
        'heldout_better_demos': selected,
        'training_start_count': len(starts),
        'demos': rows,
    }
    return np.asarray(starts, dtype=np.int64), metadata


def _load_contrast_pairs(manifest_path, expected_hash, expected_dataset_id, expected_graph_hash,
                         train_dataset, graph_target_loss_mask, horizon):
    """Validate pair triplets and return read-only memmaps without copying observations."""
    if manifest_path is None:
        return None
    manifest_path = Path(manifest_path)
    metadata = json.loads(manifest_path.read_text())
    pair_dir = manifest_path.parent
    x_row = np.load(pair_dir / metadata['arrays']['x_row'], mmap_mode='r', allow_pickle=False)
    y_row = np.load(pair_dir / metadata['arrays']['y_row'], mmap_mode='r', allow_pickle=False)
    target = np.load(pair_dir / metadata['arrays']['target'], mmap_mode='r', allow_pickle=False)
    arrays = {'x_row': x_row, 'y_row': y_row, 'target': target}
    expected_dtypes = {'x_row': np.dtype(np.int32), 'y_row': np.dtype(np.int32), 'target': np.dtype(np.float32)}
    if any(arr.dtype != expected_dtypes[name] or arr.ndim != 1 for name, arr in arrays.items()):
        raise ValueError('contrast pair arrays must be one-dimensional int32/int32/float32 triplets')
    if len(x_row) == 0 or len(x_row) != len(y_row) or len(x_row) != len(target):
        raise ValueError('contrast pair arrays must have the same non-zero row count')
    if metadata.get('row_count') != len(x_row):
        raise ValueError('contrast pair manifest row count is incorrect')
    if metadata.get('dataset_id') != expected_dataset_id or metadata.get('dataset_row_count') != len(train_dataset['observations']):
        raise ValueError('contrast pair dataset ID or dataset row count is incorrect')
    if metadata.get('graph_hash') != expected_graph_hash:
        raise ValueError('contrast pair graph hash does not match the loaded graph target')
    if expected_hash is None or metadata.get('pairs_content_sha256') != expected_hash:
        raise ValueError('contrast pair aggregate content hash does not match the expected hash')
    for name, arr in arrays.items():
        if _array_content_sha256(arr) != metadata.get(f'{name}_sha256'):
            raise ValueError(f'contrast pair {name} content hash verification failed')
    digest = hashlib.sha256()
    for name in ('x_row', 'y_row', 'target'):
        digest.update(bytes.fromhex(metadata[f'{name}_sha256']))
    if digest.hexdigest() != metadata.get('pairs_content_sha256'):
        raise ValueError('contrast pair aggregate content hash verification failed')
    row_count = len(train_dataset['observations'])
    if np.any(x_row < 0) or np.any(y_row < 0) or np.any(x_row + horizon >= row_count) or np.any(y_row + horizon >= row_count):
        raise ValueError('contrast pair row indices are outside the QC dataset')
    if not np.all(np.isfinite(target)):
        raise ValueError('contrast pair targets must be finite')
    if _array_content_sha256(train_dataset['observations']) != metadata.get('qc_observations_content_sha256'):
        raise ValueError('contrast pair x-row ordering does not match the QC observations')
    if (graph_target_loss_mask is None or not np.all(graph_target_loss_mask[x_row])
            or not np.all(graph_target_loss_mask[y_row])
            or not np.all(graph_target_loss_mask[x_row + horizon])
            or not np.all(graph_target_loss_mask[y_row + horizon])):
        raise ValueError('contrast pair rows must belong to the graph target training loss mask')
    terminals = np.asarray(train_dataset['terminals']).reshape(-1) > 0
    demo_id = np.cumsum(terminals, dtype=np.int64)
    if np.any(demo_id[x_row] == demo_id[y_row]):
        raise ValueError('contrast neighbor rows must come from a different demonstration')
    if np.any(demo_id[x_row] != demo_id[x_row + horizon]) or np.any(demo_id[y_row] != demo_id[y_row + horizon]):
        raise ValueError('contrast pair action chunks must remain within one demonstration')
    return {'x_row': x_row, 'y_row': y_row, 'target': target, 'metadata': metadata}


def _load_direct_q_provenance(config_path):
    if config_path is None:
        return None
    config = json.loads(Path(config_path).read_text())
    graph_path = Path(config['graph'])
    graph_meta = json.loads(graph_path.with_suffix('.json').read_text())
    meta = graph_meta.get('meta', {})
    provenance = meta.get('target_provenance', {})
    if graph_meta.get('content_hash') != config.get('graph_hash'):
        raise ValueError('direct-Q config graph hash does not match graph metadata')
    if config.get('spec_version') == 'v1.0':
        if config.get('anchor_mode') != 'dplus' or provenance.get('kind') != 'learned':
            raise ValueError('v1.0 graph_direct requires a learned L+ graph and dplus anchors')
        model_meta = meta.get('bridge_model_metadata', {})
        if model_meta.get('params_sha256') != config.get('state_checkpoint_sha256'):
            raise ValueError('L+ graph was not built from the configured dplus checkpoint')
        return {'kind': 'learned', 'graph_hash': config['graph_hash'], 'spec_version': 'v1.0'}
    if config.get('spec_version') in {'v1.1', 'v1.2'}:
        if config.get('anchor_mode') != 'same_object' or provenance.get('kind') != 'learned':
            raise ValueError('v1.1+ graph_direct requires a learned graph and same_object anchors')
        model_meta = meta.get('bridge_model_metadata', {})
        if model_meta.get('params_sha256') != config.get('state_checkpoint_sha256'):
            raise ValueError('same-object graph was not built from the configured frozen state checkpoint')
        if not str(meta.get('candidate_rule', '')).startswith('cross_episode_observed_object_change_v1_'):
            raise ValueError('graph_direct requires an observed object-change graph')
        return {'kind': 'learned', 'graph_hash': config['graph_hash'],
                'spec_version': config.get('spec_version')}
    if provenance.get('kind') != 'oracle_upper_bound' or provenance.get('oracle_np_max') != 1:
        raise ValueError('v0.9 graph_direct requires the O_np1 oracle_upper_bound graph')
    if meta.get('qc_eligible') != 'oracle_upper_bound':
        raise ValueError('direct-Q graph is not marked QC eligible as an oracle upper bound')
    expected_hash = 'bb5b26bf1776785d7196745d97ee1b98e177feeb7112c69ef6344c9c3b3548f9'
    if config.get('graph_hash') != expected_hash:
        raise ValueError('v0.9 graph_direct is pinned to the v0.8.4b O_np1 graph hash')
    return {'kind': 'oracle_upper_bound', 'oracle_np_max': 1, 'graph_hash': config['graph_hash']}


def _direct_action_selector(scorer, *, n_samples, action_dim, horizon, seed):
    import jax
    import jax.numpy as jnp
    from graphcritic.direct_q import puzzle_observation_window

    key = jax.random.PRNGKey(seed)
    action_size = action_dim * horizon

    def select(agent, observation, observation_history, physical_history):
        nonlocal key
        key, sample_key = jax.random.split(key)
        observations = jnp.broadcast_to(
            jnp.asarray(observation, dtype=jnp.float32), (n_samples, *np.asarray(observation).shape)
        )
        noises = jax.random.normal(sample_key, (n_samples, action_size))
        chunks = np.asarray(jax.device_get(agent.compute_flow_actions(observations, noises)))
        qpos_history = np.stack([item[0] for item in physical_history])
        button_history = np.stack([item[1] for item in physical_history])
        window, board = puzzle_observation_window(
            observation_history, scorer.state_mean, scorer.state_std,
            qpos_history=qpos_history, button_history=button_history,
            n_buttons=scorer.n_buttons, window=scorer.horizon,
        )
        if n_samples == 1:
            return chunks[0], None
        values, diagnostic = scorer.score(
            window, chunks.reshape(n_samples, horizon, action_dim), board=board,
        )
        selected = int(diagnostic['selected_index'])
        return chunks[selected], diagnostic

    return select

class LoggingHelper:
    def __init__(self, csv_loggers, wandb_logger):
        self.csv_loggers = csv_loggers
        self.wandb_logger = wandb_logger
        self.first_time = time.time()
        self.last_time = time.time()

    def log(self, data, prefix, step):
        assert prefix in self.csv_loggers, prefix
        self.csv_loggers[prefix].log(data, step=step)
        self.wandb_logger.log({f'{prefix}/{k}': v for k, v in data.items()}, step=step)

def main(_):
    target_provenance = _load_graph_target_provenance(FLAGS.graph_targets)
    direct_provenance = _load_direct_q_provenance(FLAGS.direct_q_config)
    if direct_provenance is not None:
        if (direct_provenance.get('kind') == 'oracle_upper_bound'
                and 'oracle' not in str(FLAGS.run_group).lower()):
            raise ValueError('oracle_upper_bound direct-Q runs require "oracle" in --run_group')
        if FLAGS.graph_targets is not None:
            raise ValueError('graph_direct consumes the graph config directly and must not use --graph_targets')
        target_provenance = direct_provenance
    _validate_oracle_run_group(target_provenance, FLAGS.run_group)
    FLAGS.graph_target_provenance = json.dumps(target_provenance, sort_keys=True)
    provenance_csv = _provenance_csv_value(target_provenance)
    print(f'Graph target provenance: {json.dumps(target_provenance, sort_keys=True)}', flush=True)
    exp_name = get_exp_name(FLAGS.seed)
    run = setup_wandb(project='qc', group=FLAGS.run_group, name=exp_name)
    
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, FLAGS.env_name, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()

    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    config = FLAGS.agent
    critic_mode = config.get('critic_mode', 'td')
    if critic_mode not in {'td', 'graph', 'graph_direct'}:
        raise ValueError("--agent.critic_mode must be 'td', 'graph', or 'graph_direct'")
    if config.get('graph_target_unit', 'steps') != 'steps':
        raise ValueError("QC graph-target training currently supports --agent.graph_target_unit=steps only")
    if config.get('bc_only', False):
        if FLAGS.online_steps != 0 or config.get('actor_type') != 'best-of-n':
            raise ValueError('bc_only requires offline training and the chunked best-of-n flow actor')
        if config.get('actor_num_samples') != 1:
            raise ValueError('bc_only requires one unscored flow proposal (actor_num_samples=1)')
        if FLAGS.graph_targets is not None or FLAGS.contrast_pairs is not None or FLAGS.bc_weights is not None:
            raise ValueError('bc_only does not accept graph targets, contrast pairs, or BC weights')
    graph_target_kind = config.get('graph_target_kind', 'regret')
    if graph_target_kind not in {'cost', 'regret', 'discounted'}:
        raise ValueError("--agent.graph_target_kind must be 'cost', 'regret', or 'discounted'")
    graph_mode = critic_mode == 'graph'
    direct_q_mode = critic_mode == 'graph_direct'
    if direct_q_mode:
        if FLAGS.direct_q_config is None or direct_provenance is None:
            raise ValueError('--agent.critic_mode=graph_direct requires --direct_q_config')
        if config.get('actor_type') != 'best-of-n' or not config.get('action_chunking'):
            raise ValueError('graph_direct requires best-of-n and action chunking')
        if FLAGS.horizon_length != 5 or FLAGS.online_steps != 0:
            raise ValueError('graph_direct supports five-step chunks and offline-only training')
        if FLAGS.offline_steps != 300000 or config.get('actor_num_samples') != 32:
            raise ValueError('direct-Q runs are fixed to 300k updates and 32 policy proposals')
        if FLAGS.dataset_proportion != 1.0 or FLAGS.ogbench_dataset_dir is not None or FLAGS.ogbench_dataset_path is not None:
            raise ValueError('graph_direct is pinned to the standard OGBench dataset')
        if FLAGS.eval_bc_also:
            eval_bc_prefix = True
        else:
            eval_bc_prefix = False
    else:
        if FLAGS.direct_q_config is not None:
            raise ValueError('--direct_q_config requires graph_direct mode')
        # Evaluate the actor's single unscored BC proposal alongside its
        # configured policy (including TD and graph best-of-N runs).
        eval_bc_prefix = bool(FLAGS.eval_bc_also)
    if FLAGS.ogbench_dataset_dir is not None and FLAGS.ogbench_dataset_path is not None:
        raise ValueError('choose either --ogbench_dataset_dir or --ogbench_dataset_path')
    if graph_mode and FLAGS.ogbench_dataset_dir is not None:
        raise ValueError('graph-target training does not support replaceable --ogbench_dataset_dir datasets')
    
    # data loading
    if FLAGS.ogbench_dataset_path is not None:
        env, eval_env, train_dataset, val_dataset = make_ogbench_env_and_datasets(
            FLAGS.env_name,
            dataset_path=os.path.expanduser(FLAGS.ogbench_dataset_path),
            compact_dataset=False,
        )
    elif FLAGS.ogbench_dataset_dir is not None:
        # custom ogbench dataset
        assert FLAGS.dataset_replace_interval != 0
        assert FLAGS.dataset_proportion == 1.0
        dataset_idx = 0
        dataset_paths = [
            file for file in sorted(glob.glob(f"{FLAGS.ogbench_dataset_dir}/*.npz")) if '-val.npz' not in file
        ]
        env, eval_env, train_dataset, val_dataset = make_ogbench_env_and_datasets(
            FLAGS.env_name,
            dataset_path=dataset_paths[dataset_idx],
            compact_dataset=False,
        )
    else:
        env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
            FLAGS.env_name,
            robomimic_input_type=("absolute" if FLAGS.robomimic_absolute_actions is not None else None),
        )

    v20m_action_metadata = None
    observation_override_args = (
        FLAGS.robomimic_observations, FLAGS.robomimic_next_observations,
        FLAGS.robomimic_observation_metadata,
    )
    has_observation_override = all(value is not None for value in observation_override_args)
    if any(value is not None for value in observation_override_args) and not has_observation_override:
        raise ValueError('all v2.0m observation override paths are required together')
    if FLAGS.robomimic_canonicalize_relative_pose != has_observation_override:
        raise ValueError('relative-pose reconstruction flag and disk observation overrides must be enabled together')

    if FLAGS.robomimic_absolute_actions is not None:
        if not is_robomimic_env(FLAGS.env_name) or not FLAGS.env_name.startswith("square"):
            raise ValueError('v2.0m absolute actions are supported only for Square robomimic MH')
        if FLAGS.robomimic_action_metadata is None:
            raise ValueError('--robomimic_action_metadata is required with absolute actions')
    elif FLAGS.robomimic_action_metadata is not None:
        raise ValueError('--robomimic_action_metadata requires --robomimic_absolute_actions')

    if (FLAGS.robomimic_absolute_actions is not None or has_observation_override
            or FLAGS.robomimic_two_frame_history):
        if not is_robomimic_env(FLAGS.env_name):
            raise ValueError('v2.0m action, observation, and history options require robomimic')
        import hashlib
        from envs.robomimic_utils import _check_dataset_exists
        dataset_path = Path(_check_dataset_exists(FLAGS.env_name))
        file_digest = hashlib.sha256()
        with dataset_path.open('rb') as dataset_file:
            for block in iter(lambda: dataset_file.read(1024 * 1024), b''):
                file_digest.update(block)
        expected_dataset_id = f"robomimic:{FLAGS.env_name}:{file_digest.hexdigest()}"
        fields = dict(train_dataset)
        if FLAGS.robomimic_absolute_actions is not None:
            from envs.v20m_utils import load_action_override
            action_override, v20m_action_metadata = load_action_override(
                FLAGS.robomimic_absolute_actions,
                FLAGS.robomimic_action_metadata,
                train_dataset['observations'],
                expected_dataset_id,
            )
            fields['actions'] = action_override
        if has_observation_override:
            from envs.v20m_utils import load_observation_override
            obs_override, next_obs_override, _ = load_observation_override(
                *observation_override_args,
                train_dataset['observations'], train_dataset['next_observations'], expected_dataset_id,
            )
            fields['observations'] = obs_override
            fields['next_observations'] = next_obs_override
        train_dataset = Dataset.create(**fields)

        if FLAGS.robomimic_absolute_actions is not None:
            from envs.v20m_utils import AbsoluteActionHistoryWrapper
            env = AbsoluteActionHistoryWrapper(
                env, v20m_action_metadata, two_frame_history=FLAGS.robomimic_two_frame_history,
                canonicalize_relative_pose=FLAGS.robomimic_canonicalize_relative_pose,
            )
            eval_env = AbsoluteActionHistoryWrapper(
                eval_env, v20m_action_metadata, two_frame_history=FLAGS.robomimic_two_frame_history,
                canonicalize_relative_pose=FLAGS.robomimic_canonicalize_relative_pose,
            )
        elif FLAGS.robomimic_two_frame_history or FLAGS.robomimic_canonicalize_relative_pose:
            from envs.v20m_utils import ObservationHistoryWrapper
            env = ObservationHistoryWrapper(
                env, two_frame_history=FLAGS.robomimic_two_frame_history,
                canonicalize_relative_pose=FLAGS.robomimic_canonicalize_relative_pose,
            )
            eval_env = ObservationHistoryWrapper(
                eval_env, two_frame_history=FLAGS.robomimic_two_frame_history,
                canonicalize_relative_pose=FLAGS.robomimic_canonicalize_relative_pose,
            )

    direct_scorer = None
    if direct_q_mode:
        direct_cfg = json.loads(Path(FLAGS.direct_q_config).read_text())
        if FLAGS.env_name not in direct_cfg.get('dataset_id', ''):
            raise ValueError('direct-Q dataset ID does not match --env_name')
        from graphcritic.direct_q import load_direct_q_scorer
        direct_scorer = load_direct_q_scorer(FLAGS.direct_q_config)

    if FLAGS.graph_targets is not None:
        if not graph_mode:
            raise ValueError('--graph_targets requires --agent.critic_mode=graph')
        if FLAGS.online_steps > 0:
            raise ValueError('graph-target training is offline-only; set --online_steps=0')
        if FLAGS.graph_dataset_id is None:
            raise ValueError('--graph_dataset_id is required with --graph_targets to check target provenance')
        from graphcritic.io import load_targets

        targets = load_targets(
            FLAGS.graph_targets,
            expected_dataset_id=FLAGS.graph_dataset_id,
            require_loss_mask=True,
        )
        _validate_graph_expected_hash(targets, FLAGS.graph_expected_hash)
        if targets.unit != config.get('graph_target_unit', 'steps'):
            raise ValueError('graph target unit does not match --agent.graph_target_unit')
        if targets.kind != graph_target_kind:
            raise ValueError(
                f'graph target kind {targets.kind!r} does not match '
                f'--agent.graph_target_kind={graph_target_kind!r}'
            )
        if targets.kind == 'discounted' and not np.isclose(
            float(targets.discount_gamma), float(config.get('graph_target_gamma', 0.99))
        ):
            raise ValueError('discounted target gamma does not match --agent.graph_target_gamma')
        if targets.loss_mask is None:
            raise ValueError('graph target artifact is missing graph_target_loss_mask')
        if targets.h != FLAGS.horizon_length:
            raise ValueError(
                f'graph target horizon {targets.h} does not match --horizon_length={FLAGS.horizon_length}'
            )
        target_dataset_id = targets.dataset_id.split(':')
        if len(target_dataset_id) < 3 or target_dataset_id[1] != FLAGS.env_name:
            raise ValueError('graph target dataset_id does not match --env_name')
        if targets.y.shape != (len(train_dataset['observations']),):
            raise ValueError('graph targets must preserve the complete flattened QC train-row count')
        expected_valid = _qc_chunk_valid(train_dataset['terminals'], FLAGS.horizon_length)
        if not np.array_equal(targets.valid, expected_valid):
            raise ValueError('graph target validity does not match QC sample_sequence boundaries')
        graph_target_values = targets.y
        if FLAGS.graph_target_values is not None:
            values_path = Path(FLAGS.graph_target_values)
            values_meta_path = values_path.with_suffix('.json')
            values_meta = json.loads(values_meta_path.read_text())
            target_meta = json.loads(Path(FLAGS.graph_targets).with_suffix('.json').read_text())
            mmap_values = np.load(values_path, mmap_mode='r', allow_pickle=False)
            if mmap_values.dtype != np.float32 or mmap_values.shape != (len(train_dataset['observations']),):
                raise ValueError('graph target values must be a row-aligned float32 vector')
            if values_meta.get('row_count') != len(mmap_values) or values_meta.get('dataset_id') != FLAGS.graph_dataset_id:
                raise ValueError('graph target values metadata dataset ID or row count is invalid')
            if values_meta.get('graph_hash') != targets.graph_hash:
                raise ValueError('graph target values graph hash does not match the target artifact')
            if values_meta.get('target_content_hash') != target_meta.get('content_hash'):
                raise ValueError('graph target values do not match the canonical target content hash')
            if values_meta.get('values_content_sha256') != _array_content_sha256(mmap_values):
                raise ValueError('graph target values content hash verification failed')
            if not np.array_equal(mmap_values, targets.y):
                raise ValueError('graph target memmap values differ from the canonical target artifact')
            graph_target_values = mmap_values
        train_dataset = dict(train_dataset)
        train_dataset['graph_target'] = graph_target_values
        train_dataset['graph_target_valid'] = targets.valid
        train_dataset['graph_target_loss_mask'] = targets.loss_mask
    elif graph_mode:
        raise ValueError('--agent.critic_mode=graph requires --graph_targets')
    if FLAGS.graph_target_values is not None and FLAGS.graph_targets is None:
        raise ValueError('--graph_target_values requires --graph_targets')

    contrast_pairs = None
    if FLAGS.contrast_pairs is not None:
        if not graph_mode or FLAGS.graph_targets is None:
            raise ValueError('--contrast_pairs requires graph critic mode and graph targets')
        if FLAGS.online_steps > 0 or FLAGS.horizon_length != 5:
            raise ValueError('contrast pairs require offline-only five-step chunk training')
        if (FLAGS.contrast_pair_expected_hash is None or FLAGS.contrast_pair_dataset_id is None
                or FLAGS.contrast_pair_graph_hash is None):
            raise ValueError('--contrast_pairs requires expected hash, dataset ID, and graph hash')
        contrast_pairs = _load_contrast_pairs(
            FLAGS.contrast_pairs,
            FLAGS.contrast_pair_expected_hash,
            FLAGS.contrast_pair_dataset_id,
            FLAGS.contrast_pair_graph_hash,
            train_dataset,
            train_dataset.get('graph_target_loss_mask'),
            FLAGS.horizon_length,
        )
        train_dataset = dict(train_dataset)
        print(
            f"Loaded {len(contrast_pairs['x_row'])} memmapped contrast pairs "
            f"({contrast_pairs['metadata']['pairs_content_sha256']})",
            flush=True,
        )
    elif any(value is not None for value in (
            FLAGS.contrast_pair_expected_hash, FLAGS.contrast_pair_dataset_id, FLAGS.contrast_pair_graph_hash)):
        raise ValueError('contrast pair metadata flags require --contrast_pairs')

    bc_weight_mode = config.get('bc_weight_mode', 'none')
    if bc_weight_mode not in {'none', 'graph_adv'}:
        raise ValueError("--agent.bc_weight_mode must be 'none' or 'graph_adv'")
    if bc_weight_mode == 'none':
        if FLAGS.bc_weights is not None:
            raise ValueError('--bc_weights is only valid with --agent.bc_weight_mode=graph_adv')
    else:
        if FLAGS.bc_weights is None or FLAGS.bc_weight_expected_hash is None or FLAGS.bc_weight_dataset_id is None:
            raise ValueError('graph_adv requires --bc_weights, --bc_weight_expected_hash, and --bc_weight_dataset_id')
        if not config.get('action_chunking') or FLAGS.horizon_length != 5:
            raise ValueError('graph_adv currently requires five-step action chunking')
        metadata_path = Path(FLAGS.bc_weights).with_suffix('.json')
        metadata = json.loads(metadata_path.read_text())
        weights = np.load(FLAGS.bc_weights, mmap_mode='r', allow_pickle=False)
        if weights.dtype != np.float32 or weights.shape != (len(train_dataset['observations']),):
            raise ValueError('BC weights must be a row-aligned float32 vector matching the complete QC dataset')
        if metadata.get('row_count') != len(weights) or metadata.get('dataset_id') != FLAGS.bc_weight_dataset_id:
            raise ValueError('BC weight metadata dataset ID or row count does not match the requested dataset')
        if metadata.get('weights_content_sha256') != FLAGS.bc_weight_expected_hash:
            raise ValueError('BC weight metadata content hash does not match --bc_weight_expected_hash')
        if _array_content_sha256(weights) != FLAGS.bc_weight_expected_hash:
            raise ValueError('BC weight array content hash verification failed')
        if _array_content_sha256(train_dataset['observations']) != metadata.get('qc_observations_content_sha256'):
            raise ValueError('BC weight row order does not match the QC observation array')
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError('BC weights must be finite and non-negative')
        train_dataset = dict(train_dataset)
        train_dataset['bc_weight'] = weights

    # house keeping
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    online_rng, rng = jax.random.split(jax.random.PRNGKey(FLAGS.seed), 2)
    log_step = 0
    
    discount = FLAGS.discount
    config["horizon_length"] = FLAGS.horizon_length

    # handle dataset
    def process_train_dataset(ds):
        """
        Process the train dataset to 
            - handle dataset proportion
            - handle sparse reward
            - convert to action chunked dataset
        """

        ds = Dataset.create(**ds)
        if FLAGS.dataset_proportion < 1.0:
            new_size = int(len(ds['masks']) * FLAGS.dataset_proportion)
            ds = Dataset.create(
                **{k: v[:new_size] for k, v in ds.items()}
            )
        
        if is_robomimic_env(FLAGS.env_name):
            penalty_rewards = ds["rewards"] - 1.0
            ds_dict = {k: v for k, v in ds.items()}
            ds_dict["rewards"] = penalty_rewards
            ds = Dataset.create(**ds_dict)
        
        if FLAGS.sparse:
            # Create a new dataset with modified rewards instead of trying to modify the frozen one
            sparse_rewards = (ds["rewards"] != 0.0) * -1.0
            ds_dict = {k: v for k, v in ds.items()}
            ds_dict["rewards"] = sparse_rewards
            ds = Dataset.create(**ds_dict)

        return ds
    
    train_dataset = process_train_dataset(train_dataset)
    train_dataset.two_frame_history = bool(FLAGS.robomimic_two_frame_history)
    if FLAGS.robomimic_holdout_better_demos > 0:
        if FLAGS.online_steps != 0 or not is_robomimic_env(FLAGS.env_name):
            raise ValueError('the better-demo holdout requires offline-only robomimic training')
        train_starts, split_metadata = _robomimic_training_starts(
            FLAGS.env_name, FLAGS.robomimic_holdout_better_demos, FLAGS.seed, FLAGS.horizon_length,
        )
        if len(train_dataset['observations']) != sum(item['frames'] for item in split_metadata['demos']):
            raise ValueError('HDF5 flattened demo order does not match the QC dataset row count')
        train_dataset.train_start_indices = train_starts
        split_metadata['training_starts_content_sha256'] = _array_content_sha256(train_starts)
        split_path = Path(FLAGS.save_dir) / 'training_data_split.json'
        split_path.write_text(json.dumps(split_metadata, indent=2, sort_keys=True) + '\n')
        print(
            f"Held out {len(split_metadata['heldout_better_demos'])} better demos; "
            f"training sequence starts={len(train_starts)}",
            flush=True,
        )
    example_batch = train_dataset.sample(())
    
    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Setup logging.
    prefixes = ["eval", "env"]
    if eval_bc_prefix:
        prefixes.append('eval_bc')
    if FLAGS.offline_steps > 0:
        prefixes.append("offline_agent")
    if FLAGS.online_steps > 0:
        prefixes.append("online_agent")

    logger = LoggingHelper(
        csv_loggers={prefix: CsvLogger(os.path.join(FLAGS.save_dir, f"{prefix}.csv")) 
                    for prefix in prefixes},
        wandb_logger=wandb,
    )

    offline_init_time = time.time()
    # Offline RL
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + 1)):
        log_step += 1

        if FLAGS.ogbench_dataset_dir is not None and FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0:
            dataset_idx = (dataset_idx + 1) % len(dataset_paths)
            print(f"Using new dataset: {dataset_paths[dataset_idx]}", flush=True)
            train_dataset, val_dataset = make_ogbench_env_and_datasets(
                FLAGS.env_name,
                dataset_path=dataset_paths[dataset_idx],
                compact_dataset=False,
                dataset_only=True,
                cur_env=env,
            )
            train_dataset = process_train_dataset(train_dataset)

        batch = train_dataset.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=discount)

        if contrast_pairs is not None:
            pair_indices = np.random.randint(len(contrast_pairs['x_row']), size=config['batch_size'])
            x_rows = np.asarray(contrast_pairs['x_row'][pair_indices], dtype=np.int64)
            y_rows = np.asarray(contrast_pairs['y_row'][pair_indices], dtype=np.int64)
            action_rows = y_rows[:, None] + np.arange(FLAGS.horizon_length, dtype=np.int64)[None, :]
            batch.update({
                'contrast_observations': train_dataset['observations'][x_rows],
                'contrast_actions': train_dataset['actions'][action_rows],
                'contrast_target': np.asarray(contrast_pairs['target'][pair_indices], dtype=np.float32),
            })

        agent, offline_info = agent.update(batch)

        if i % FLAGS.log_interval == 0:
            offline_info['graph_target_provenance'] = provenance_csv
            logger.log(offline_info, "offline_agent", step=log_step)
        
        # saving
        if FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, log_step)

        # eval
        should_eval = (
            FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0
        ) or (
            i == FLAGS.offline_steps
            and (
                FLAGS.eval_interval == 0
                or FLAGS.offline_steps % FLAGS.eval_interval != 0
            )
        )
        if should_eval:
            # during eval, the action chunk is executed fully
            eval_kwargs = dict(
                agent=agent,
                env=eval_env,
                action_dim=example_batch["actions"].shape[-1],
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            if FLAGS.eval_reset_seed_start >= 0:
                eval_kwargs['reset_seed_start'] = FLAGS.eval_reset_seed_start
            if direct_q_mode:
                action_dim = example_batch["actions"].shape[-1]
                eval_kwargs['action_selector'] = _direct_action_selector(
                    direct_scorer, n_samples=config['actor_num_samples'],
                    action_dim=action_dim, horizon=FLAGS.horizon_length, seed=FLAGS.seed + i,
                )
            eval_info, _, _ = evaluate(**eval_kwargs)
            eval_info['graph_target_provenance'] = provenance_csv
            logger.log(eval_info, "eval", step=log_step)
            if direct_q_mode and eval_bc_prefix:
                bc_info, _, _ = evaluate(
                    **{
                        **eval_kwargs,
                        'action_selector': _direct_action_selector(
                            direct_scorer, n_samples=1,
                            action_dim=action_dim, horizon=FLAGS.horizon_length,
                            seed=FLAGS.seed + i + 0xBC,
                        ),
                    }
                )
                bc_info['graph_target_provenance'] = provenance_csv
                logger.log(bc_info, 'eval_bc', step=log_step)
            elif eval_bc_prefix:
                bc_info, _, _ = evaluate(**eval_kwargs, bc_only=True)
                bc_info['graph_target_provenance'] = provenance_csv
                logger.log(bc_info, 'eval_bc', step=log_step)

    # transition from offline to online
    replay_buffer = ReplayBuffer.create_from_initial_dataset(
        dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
    )
        
    ob, _ = env.reset()
    
    action_queue = []
    action_dim = example_batch["actions"].shape[-1]

    # Online RL
    update_info = {}

    from collections import defaultdict
    data = defaultdict(list)
    online_init_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.online_steps + 1)):
        log_step += 1
        online_rng, key = jax.random.split(online_rng)
        
        # during online rl, the action chunk is executed fully
        if len(action_queue) == 0:
            action = agent.sample_actions(observations=ob, rng=key)

            action_chunk = np.array(action).reshape(-1, action_dim)
            for action in action_chunk:
                action_queue.append(action)
        action = action_queue.pop(0)
        
        next_ob, int_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if FLAGS.save_all_online_states:
            state = env.get_state()
            data["steps"].append(i)
            data["obs"].append(np.copy(next_ob))
            data["qpos"].append(np.copy(state["qpos"]))
            data["qvel"].append(np.copy(state["qvel"]))
            if "button_states" in state:
                data["button_states"].append(np.copy(state["button_states"]))
        
        # logging useful metrics from info dict
        env_info = {}
        for key, value in info.items():
            if key.startswith("distance"):
                env_info[key] = value
        # always log this at every step
        logger.log(env_info, "env", step=log_step)

        if 'antmaze' in FLAGS.env_name and (
            'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
        ):
            # Adjust reward for D4RL antmaze.
            int_reward = int_reward - 1.0
        elif is_robomimic_env(FLAGS.env_name):
            # Adjust online (0, 1) reward for robomimic
            int_reward = int_reward - 1.0

        if FLAGS.sparse:
            assert int_reward <= 0.0
            int_reward = (int_reward != 0.0) * -1.0

        transition = dict(
            observations=ob,
            actions=action,
            rewards=int_reward,
            terminals=float(done),
            masks=1.0 - terminated,
            next_observations=next_ob,
        )
        replay_buffer.add_transition(transition)
        
        # done
        if done:
            ob, _ = env.reset()
            action_queue = []  # reset the action queue
        else:
            ob = next_ob

        if i >= FLAGS.start_training:
            batch = replay_buffer.sample_sequence(config['batch_size'] * FLAGS.utd_ratio, 
                        sequence_length=FLAGS.horizon_length, discount=discount)
            batch = jax.tree.map(lambda x: x.reshape((
                FLAGS.utd_ratio, config["batch_size"]) + x.shape[1:]), batch)

            agent, update_info["online_agent"] = agent.batch_update(batch)
            
        if i % FLAGS.log_interval == 0:
            for key, info in update_info.items():
                logger.log(info, key, step=log_step)
            update_info = {}

        if i == FLAGS.online_steps - 1 or \
            (FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0):
            eval_info, _, _ = evaluate(
                agent=agent,
                env=eval_env,
                action_dim=action_dim,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            eval_info['graph_target_provenance'] = provenance_csv
            logger.log(eval_info, "eval", step=log_step)

        # saving
        if FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, log_step)

    end_time = time.time()

    for key, csv_logger in logger.csv_loggers.items():
        csv_logger.close()

    if FLAGS.save_all_online_states:
        c_data = {"steps": np.array(data["steps"]),
                 "qpos": np.stack(data["qpos"], axis=0), 
                 "qvel": np.stack(data["qvel"], axis=0), 
                 "obs": np.stack(data["obs"], axis=0), 
                 "offline_time": online_init_time - offline_init_time,
                 "online_time": end_time - online_init_time,
        }
        if len(data["button_states"]) != 0:
            c_data["button_states"] = np.stack(data["button_states"], axis=0)
        np.savez(os.path.join(FLAGS.save_dir, "data.npz"), **c_data)

    # Offline W&B runs have no URL. Keep the run artifacts local without
    # turning an otherwise completed training job into a shutdown error.
    if run.url is not None:
        with open(os.path.join(FLAGS.save_dir, 'token.tk'), 'w') as f:
            f.write(run.url)

if __name__ == '__main__':
    app.run(main)
