import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


def bc_flow_chunk_loss(error, valid, *, mode='none', weight=None):
    """BC flow loss with optional row weights; `none` preserves the legacy op."""
    if mode == 'none':
        return jnp.mean(error * valid[..., None])
    if mode != 'graph_adv':
        raise ValueError("bc_weight_mode must be 'none' or 'graph_adv'")
    if weight is None:
        raise ValueError("graph_adv BC loss requires per-row weights")
    return jnp.mean(error * valid[..., None] * weight.reshape((-1, 1, 1)))


def _combine_contrast_pair_loss(data_loss, contrast_loss=None):
    """Keep the original graph loss exactly when contrast pairs are disabled."""
    return data_loss if contrast_loss is None else data_loss + contrast_loss


def _masked_spearman(prediction, target, mask):
    """JAX-compatible Spearman correlation with average ranks for ties."""
    prediction = jnp.ravel(prediction)
    target = jnp.ravel(target)
    mask = jnp.ravel(mask).astype(jnp.bool_)

    def ranks(values):
        left = values[:, None]
        right = values[None, :]
        valid_right = mask[None, :]
        less = jnp.sum(valid_right & (right < left), axis=1)
        ties = jnp.sum(valid_right & (right == left), axis=1)
        return less.astype(jnp.float32) + 0.5 * (ties.astype(jnp.float32) - 1.0)

    pred_rank = ranks(prediction)
    target_rank = ranks(target)
    count = jnp.maximum(jnp.sum(mask), 1).astype(jnp.float32)
    pred_mean = jnp.sum(jnp.where(mask, pred_rank, 0.0)) / count
    target_mean = jnp.sum(jnp.where(mask, target_rank, 0.0)) / count
    pred_centered = jnp.where(mask, pred_rank - pred_mean, 0.0)
    target_centered = jnp.where(mask, target_rank - target_mean, 0.0)
    covariance = jnp.sum(pred_centered * target_centered)
    scale = jnp.sqrt(jnp.sum(pred_centered ** 2) * jnp.sum(target_centered ** 2))
    corr = covariance / jnp.maximum(scale, 1e-8)
    return jnp.where((jnp.sum(mask) >= 2) & (scale > 1e-8), corr, 0.0)

class ACFQLAgent(flax.struct.PyTreeNode):
    """Flow Q-learning (FQL) agent with action chunking. 
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def _actor_q(self, observations, actions, *, best_of_n=False):
        """Return values with the actor's maximize convention in either mode."""
        if self.config.get('bc_only', False):
            return jnp.zeros(actions.shape[:-1], dtype=actions.dtype)
        qs = self.network.select('critic')(observations, actions=actions)
        if self.config.get('critic_mode', 'td') == 'graph_direct':
            # The external direct-Q scorer selects actions outside the JAX
            # training agent. This value is used only to preserve the sampler
            # API when a caller asks for a single policy proposal.
            return jnp.zeros(qs.shape[1:], dtype=qs.dtype)
        if self.config.get('critic_mode', 'td') == 'graph':
            # The critic estimates a non-negative graph target. Maximizing the
            # negative ensemble maximum chooses the smallest cost or regret.
            return -jnp.max(jax.nn.softplus(qs), axis=0)
        if not best_of_n or self.config['q_agg'] == 'mean':
            return qs.mean(axis=0)
        return qs.min(axis=0)

    def critic_loss(self, batch, grad_params, rng):
        """Compute the FQL critic loss."""

        if self.config.get('bc_only', False):
            return jnp.zeros((), dtype=jnp.float32), {'critic_loss': jnp.zeros((), dtype=jnp.float32)}

        if self.config.get('critic_mode', 'td') == 'graph_direct':
            return jnp.zeros((), dtype=jnp.float32), {'critic_loss': jnp.zeros((), dtype=jnp.float32)}

        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :] # take the first action
        
        q = self.network.select('critic')(batch['observations'], actions=batch_actions, params=grad_params)

        if self.config.get('critic_mode', 'td') == 'graph':
            # Cost/regret targets are stored per flattened QC row and correspond to the
            # first row of the sampled action chunk.
            # sample_sequence attaches these row-aligned annotations at the
            # sampled chunk start, so they arrive as (batch,), unlike the
            # temporal `valid` mask which has shape (batch, horizon).
            target_cost = jnp.reshape(
                batch['graph_target'], (batch['graph_target'].shape[0], -1)
            )[:, 0]
            graph_valid = jnp.reshape(
                batch['graph_target_valid'], (batch['graph_target_valid'].shape[0], -1)
            )[:, 0].astype(jnp.bool_)
            if 'graph_target_loss_mask' not in batch:
                raise ValueError('graph critic batch is missing graph_target_loss_mask')
            loss_mask = jnp.reshape(
                batch['graph_target_loss_mask'],
                (batch['graph_target_loss_mask'].shape[0], -1),
            )[:, 0].astype(jnp.bool_)
            valid = graph_valid & loss_mask & batch['valid'][..., -1].astype(jnp.bool_)
            q = jax.nn.softplus(q)
            mask = valid[None, :].astype(q.dtype)
            denom = jnp.maximum(jnp.sum(mask) * q.shape[0], 1.0)
            critic_loss = jnp.sum(jnp.square(q - target_cost[None, :]) * mask) / denom
            ensemble_mean = jnp.mean(q, axis=0)
            pred_mean = jnp.sum(ensemble_mean * valid) / jnp.maximum(jnp.sum(valid), 1)
            target_mean = jnp.sum(target_cost * valid) / jnp.maximum(jnp.sum(valid), 1)
            kind = self.config.get('graph_target_kind', 'regret')
            metrics = {
                'critic_loss': critic_loss,
                'graph_target_valid_frac': jnp.mean(valid.astype(jnp.float32)),
                'graph_target_spearman': _masked_spearman(ensemble_mean, target_cost, valid),
            }
            if kind == 'regret':
                metrics.update({
                    'regret_pred_mean': pred_mean,
                    'regret_target_mean': target_mean,
                    'regret_batch_spearman': metrics['graph_target_spearman'],
                })
            else:
                prefix = 'discounted' if kind == 'discounted' else 'cost'
                metrics.update({
                    f'{prefix}_mean': pred_mean,
                    f'{prefix}_target_mean': target_mean,
                    f'{prefix}_max': q.max(),
                    f'{prefix}_min': q.min(),
                })
            if 'contrast_observations' in batch:
                required = {'contrast_actions', 'contrast_target'}
                if not required.issubset(batch):
                    raise ValueError('contrast critic batch is missing actions or targets')
                contrast_actions = jnp.reshape(
                    batch['contrast_actions'], (batch['contrast_actions'].shape[0], -1)
                )
                contrast_q = self.network.select('critic')(
                    batch['contrast_observations'], actions=contrast_actions, params=grad_params
                )
                contrast_target = jnp.reshape(batch['contrast_target'], (-1,))
                if contrast_target.shape[0] != contrast_q.shape[1]:
                    raise ValueError('contrast pair target count does not match critic predictions')
                contrast_loss = jnp.mean(jnp.square(jax.nn.softplus(contrast_q) - contrast_target[None, :]))
                critic_loss = _combine_contrast_pair_loss(critic_loss, contrast_loss)
                metrics.update({
                    'contrast_pair_loss': contrast_loss,
                    'contrast_pair_count': jnp.asarray(contrast_target.shape[0], dtype=jnp.float32),
                })
            return critic_loss, metrics

        # Original TD loss, unchanged for the baseline.
        rng, sample_rng = jax.random.split(rng)
        next_actions = self.sample_actions(batch['next_observations'][..., -1, :], rng=sample_rng)
        next_qs = self.network.select(f'target_critic')(batch['next_observations'][..., -1, :], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)
        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_q
        critic_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()
        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the FQL actor loss."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))  # fold in horizon_length together with action_dim
        else:
            batch_actions = batch["actions"][..., 0, :] # take the first one
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # BC flow loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)

        # only bc on the valid chunk indices
        if self.config["action_chunking"]:
            chunk_error = jnp.reshape(
                (pred - vel) ** 2,
                (batch_size, self.config["horizon_length"], self.config["action_dim"]),
            )
            weight_mode = self.config.get('bc_weight_mode', 'none')
            bc_flow_loss = bc_flow_chunk_loss(
                chunk_error, batch["valid"], mode=weight_mode,
                weight=batch.get('bc_weight') if weight_mode == 'graph_adv' else None,
            )
        else:
            bc_flow_loss = jnp.mean(jnp.square(pred - vel))

        if self.config["actor_type"] == "distill-ddpg":
            # Distillation loss.
            rng, noise_rng = jax.random.split(rng)
            noises = jax.random.normal(noise_rng, (batch_size, action_dim))
            target_flow_actions = self.compute_flow_actions(batch['observations'], noises=noises)
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
            distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)
            
            # Q loss.
            actor_actions = jnp.clip(actor_actions, -1, 1)

            q = self._actor_q(batch['observations'], actor_actions)
            # In graph mode _actor_q is -max_ensemble softplus(Q), so this is
            # mean(max_ensemble softplus(Q)) as specified for FQL regret.
            q_loss = -q.mean()
        else:
            distill_loss = jnp.zeros(())
            q_loss = jnp.zeros(())

        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha'] * distill_loss + q_loss

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        if self.config.get('bc_only', False):
            critic_loss = jnp.zeros((), dtype=jnp.float32)
            critic_info = {'critic_loss': critic_loss}
        else:
            critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(agent, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        mode = agent.config.get('critic_mode', 'td')
        if not agent.config.get('bc_only', False) and mode not in {'graph', 'graph_direct'}:
            agent.target_update(new_network, 'critic')
        elif mode == 'graph_direct':
            # Keep the unused critic and target critic bit-identical even when
            # a caller supplies AdamW/weight decay in the shared optimizer.
            params = flax.core.unfreeze(new_network.params)
            old_params = agent.network.params
            params['modules_critic'] = old_params['modules_critic']
            params['modules_target_critic'] = old_params['modules_target_critic']
            new_network = new_network.replace(params=flax.core.freeze(params))
        # In BC-only mode, critic loss is a scalar zero and the actor objective
        # has no critic term. With the shared QC optimizer's zero weight decay,
        # critic gradients remain exactly zero, so preserve its original pytree
        # type and skip target updates.
        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        return self._update(self, batch)
    
    @jax.jit
    def batch_update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        # update_size = batch["observations"].shape[0]
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)
    
    @jax.jit
    def sample_actions(
        self,
        observations,
        rng=None,
    ):
        
        if self.config["actor_type"] == "distill-ddpg":
            noises = jax.random.normal(
                rng,
                (
                    *observations.shape[: -len(self.config['ob_dims'])],  # batch_size
                    self.config['action_dim'] * \
                        (self.config['horizon_length'] if self.config["action_chunking"] else 1),
                ),
            )
            actions = self.network.select(f'actor_onestep_flow')(observations, noises)
            actions = jnp.clip(actions, -1, 1)

        elif self.config["actor_type"] == "best-of-n":
            action_dim = self.config['action_dim'] * \
                        (self.config['horizon_length'] if self.config["action_chunking"] else 1)
            noises = jax.random.normal(
                rng,
                (
                    *observations.shape[: -len(self.config['ob_dims'])],  # batch_size
                    self.config["actor_num_samples"], action_dim
                ),
            )
            observations = jnp.repeat(observations[..., None, :], self.config["actor_num_samples"], axis=-2)
            actions = self.compute_flow_actions(observations, noises)
            actions = jnp.clip(actions, -1, 1)
            q = self._actor_q(observations, actions, best_of_n=True)
            indices = jnp.argmax(q, axis=-1)

            bshape = indices.shape
            indices = indices.reshape(-1)
            bsize = len(indices)
            actions = jnp.reshape(actions, (-1, self.config["actor_num_samples"], action_dim))[jnp.arange(bsize), indices, :].reshape(
                bshape + (action_dim,))

        return actions

    @jax.jit
    def compute_flow_actions(
        self,
        observations,
        noises,
    ):
        """Compute actions from the BC flow model using the Euler method."""
        if self.config['encoder'] is not None:
            observations = self.network.select('actor_bc_flow_encoder')(observations)
        actions = noises
        # Euler method.
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_bc_flow')(observations, actions, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = ex_actions.shape[-1]
        if config["action_chunking"]:
            full_actions = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        else:
            full_actions = ex_actions
        full_action_dim = full_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_bc_flow'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        # Define networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
            encoder=encoders.get('critic'),
        )

        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=full_action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_bc_flow'),
            use_fourier_features=config["use_fourier_features"],
            fourier_feature_dim=config["fourier_feature_dim"],
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=full_action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        
        network_info = dict(
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, full_actions, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, full_actions)),
            critic=(critic_def, (ex_observations, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, full_actions)),
        )
        if encoders.get('actor_bc_flow') is not None:
            # Add actor_bc_flow_encoder to ModuleDict to make it separately callable.
            network_info['actor_bc_flow_encoder'] = (encoders.get('actor_bc_flow'), (ex_observations,))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        if config["weight_decay"] > 0.:
            network_tx = optax.adamw(learning_rate=config['lr'], weight_decay=config["weight_decay"])
        else:
            network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        if config.get('critic_mode', 'td') == 'graph_direct':
            # Keep the parameter tree and Adam moments on the same pytree type.
            # In recent Flax/JAX combinations ModuleDict.init returns a dict,
            # while graph-direct's immutable parameter replacement below uses
            # FrozenDict; freezing before optimizer initialization avoids a
            # dict/FrozenDict mismatch on the first gradient update.
            network_params = flax.core.unfreeze(network_params)
            network_params['modules_target_critic'] = network_params['modules_critic']
            network_params = flax.core.freeze(network_params)
        network = TrainState.create(network_def, network_params, tx=network_tx)

        if config.get('critic_mode', 'td') != 'graph_direct':
            params = network.params
            params[f'modules_target_critic'] = params[f'modules_critic']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():

    config = ml_collections.ConfigDict(
        dict(
            agent_name='acfql',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=100.0,  # BC coefficient (need to be tuned for each environment).
            num_qs=2, # critic ensemble size
            flow_steps=10,  # Number of flow steps.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            horizon_length=ml_collections.config_dict.placeholder(int), # will be set
            action_chunking=True,  # False means n-step return
            actor_type="distill-ddpg",
            actor_num_samples=32,  # for actor_type="best-of-n" only
            critic_mode='td',  # 'td' baseline or offline graph-cost regression.
            bc_weight_mode='none',  # Optional graph-advantage row weights.
            bc_only=False,  # Train and sample only the flow-BC actor; keep critics inert.
            graph_target_unit='steps',
            graph_target_kind='regret',
            graph_target_gamma=0.99,
            use_fourier_features=False,
            fourier_feature_dim=64,
            weight_decay=0.,
        )
    )
    return config
