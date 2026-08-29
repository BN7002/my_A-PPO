# 04 06 2026
from numpy import roll
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import gymnasium
import numpy as np

import psutil
import gc
import time

# 
UPDATE_EVERY = 512
N_ENVS = 1
FLATTENED_OBS_DIM = 4

class CappedRolloutBuffer:
    def __init__(self, max_steps: int, num_envs: int, obs_dim: int, device='cpu'):
        self.max_steps = max_steps+1
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.device = device
        
        # Preallocate as NumPy arrays (faster than torch on CPU for writes)
        self.obs = np.zeros((self.max_steps, num_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.max_steps, num_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.max_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((self.max_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((self.max_steps, num_envs), dtype=np.float32)
        self.terminated = np.zeros((self.max_steps, num_envs), dtype=bool)
        self.truncated = np.zeros((self.max_steps, num_envs), dtype=bool)
        
        self.pos = 0  # current write position
    
    def add(self, obs, action, log_prob, value, reward, terminated, truncated):
        # All inputs should be numpy arrays or scalars
        # print("self.pos, ", self.pos)
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.log_probs[self.pos] = log_prob
        self.values[self.pos] = value
        self.rewards[self.pos] = reward
        self.terminated[self.pos] = terminated
        self.truncated[self.pos] = truncated
        self.pos += 1
        
    def get_and_reset(self):
        # Slice to actual length, convert to torch on the fly
        T = self.pos
        data = {
            'obs': torch.tensor(self.obs[:T], device=self.device),
            'actions': torch.tensor(self.actions[:T], device=self.device),
            'log_probs': torch.tensor(self.log_probs[:T], device=self.device),
            'values': torch.tensor(self.values[:T], device=self.device),
            'rewards': torch.tensor(self.rewards[:T], device=self.device),
            'terminated': torch.tensor(self.terminated[:T], device=self.device),
            'truncated': torch.tensor(self.truncated[:T], device=self.device)
        }
        self.pos = 0
        return data
class RolloutBuffer:
    """
    A simple tensor-based buffer for storing rollout data in PPO.
    Stores observations, actions, log-probs, values, rewards, and done masks.
    After rollout is collected, call `get()` to retrieve stacked tensors.
    """
    def __init__(self, device=torch.device('cpu')):
        self.device = device
        self.reset()

    def reset(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.terminated = []
        self.truncated = []
    def add(self, obs: np.ndarray, action: torch.Tensor, log_prob: torch.Tensor, value: torch.Tensor, reward: np.ndarray, terminated: np.ndarray, truncated: np.ndarray):

        # Expect inputs as torch.Tensor (or convertible)
        self.obs.append(torch.tensor(obs).to(self.device))
        self.actions.append(action.to(self.device))
        self.log_probs.append(log_prob.to(self.device))
        self.values.append(value.to(self.device))
        self.rewards.append(torch.tensor(reward, device=self.device, dtype=torch.float))
        self.terminated.append(torch.tensor(terminated, device=self.device, dtype=torch.bool))
        self.truncated.append(torch.tensor(truncated, device=self.device, dtype=torch.bool))

    def get(self):
        # Stack lists into a single Tensor of shape [T, N, ...]
        obs      = torch.stack(self.obs)      # [T, N, obs_dim]
        actions  = torch.stack(self.actions)  # [T, N]
        log_probs= torch.stack(self.log_probs)# [T, N]
        values   = torch.stack(self.values).squeeze(-1) # [T, N]
        rewards  = torch.stack(self.rewards)  # [T, N]
        terminated    = torch.stack(self.terminated)    # [T, N]
        truncated = torch.stack(self.truncated)
        return {
            'obs': obs,
            'actions': actions,
            'log_probs': log_probs,
            'values': values,
            'rewards': rewards,
            'terminated': terminated,
            'truncated': truncated
        }

class RewardNormalizer:
    """
    Maintains a running estimate of reward mean & variance via Welford’s algorithm,
    so you can normalize rewards online without blowing your graph.
    """
    def __init__(self, eps: float = 1e-8, device=torch.device('cpu')):
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.eps = eps
        self.device = device
        self.min_std = torch.tensor(0.0, device=self.device)
    @property
    def variance(self):
        # population variance
        return self.M2 / max(self.count, 1)

    @property
    def std(self):
        return torch.max((self.variance + self.eps) ** 0.5, self.min_std)

    def update(self, x: torch.Tensor):
        """
        Update the running mean/variance with a new batch of rewards.
        Args:
            rewards: Tensor of shape [T, N] or [batch_size], on CPU or GPU.
        """
        # Flatten to 1D and send to CPU floats for stability
        r = x.detach().float().view(-1).to('cpu')

        for x_ in r:
            self.count += 1
            delta = x_ - self.mean
            self.mean += delta / self.count
            delta2 = x_ - self.mean
            self.M2 += delta * delta2

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize a batch of rewards using the current running std.
        """
        return (x - self.mean) / torch.sqrt(self.std.to(x.device))
class APO:
    def __init__(self, policy: nn.Module, critic: nn.Module,
                 gamma: float = 1.0, clip_eps: float = 0.2,
                 lambda_: float = 0.96, norm_eps: float = 1e-8,
                 entropy_coef: float = 0.01, nu: float = 0.01,
                 device=torch.device('cuda'), global_reward_norm: RewardNormalizer = None):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.lambda_ = lambda_
        self.norm_eps = norm_eps
        self.entropy_coef = entropy_coef
        self.device = device
        self.global_reward_norm = global_reward_norm
        
        self.global_return_norm = RewardNormalizer(device=torch.device("cuda"))
        self.normalize_returns = True
        self.normalize_rewards = True

        self.skip_norm_updates = 1
        self.skip_norm_updates_iter = 0

        self.policy = policy.to(self.device)
        self.critic = critic.to(self.device)
        self.optimPolicy = optim.Adam(policy.parameters(), lr=3e-3)
        self.optimCritic = optim.Adam(critic.parameters(), lr=3e-3)


        ## APO (Average-Reward Policy Optimization — arXiv:2106.03442)
        self.apo_alfa = 0.001
        self.eta_hat = torch.tensor(0.0, device=self.device)
        self.value_mean_ema = torch.tensor(0.0, device=self.device)
        # nu: Average Value Constraint coefficient (target correction gain).
        self.nu = nu


    def _calculate_returns(self, Rewards_t, mask):
        Returns, mean_ema_reward = self._calculate_reward_attribution(Rewards_t, mask)
        return Returns, mean_ema_reward
    def _calculate_reward_attribution(self, Rewards_t, mask):
        T, N = Rewards_t.shape
        returns = torch.zeros_like(Rewards_t, device=self.device)

        batch_reward_mean = Rewards_t.detach().mean()
        self.eta_hat = (1.0 - self.apo_alfa) * self.eta_hat \
            + self.apo_alfa * batch_reward_mean
        mean_ema_reward = torch.ones_like(Rewards_t) * self.eta_hat
        ## end

        prev_return = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            prev_return = Rewards_t[t] + self.gamma * prev_return * mask[t]
            returns[t] = prev_return
        return returns, mean_ema_reward
    def calculate_all(self, rewards: torch.Tensor, values: torch.Tensor,
                      dones: torch.Tensor, bootstrap_value: torch.Tensor = None):
        """
        rewards: Tensor [T, N]
        values:  Tensor [T, N]
        dones:   Bool Tensor [T, N]
        bootstrap_value: optional (N,) tensor with V(s_T) — the value of the
                 state ONE STEP PAST the window end.  When given, the last
                 transition gets the exact target r - eta_hat + V(s_T); when
                 None, falls back to the self-referential values[-1] (last
                 residual reduces to r - eta_hat).
        critic_target, advantages: Tensor [T, N]
        """
        rewards = rewards.to(self.device)
        values = values.to(self.device)
        dones = dones.to(self.device)
        mask = (~dones).float()

        # 1) Optionally update & normalize rewards
        if self.normalize_rewards and self.global_reward_norm is not None:
            # update the running stats
            self.global_reward_norm.update(rewards)
            # apply normalization in-place for return/GAE
            rewards = self.global_reward_norm.normalize(rewards).to(self.device)

        # Compute returns (legacy, gamma applies HERE only)
        T, N = rewards.shape
        returns = torch.zeros_like(rewards, device=self.device)
        returns, mean_ema_reward = self._calculate_returns(rewards, mask)
        if self.global_return_norm and self.normalize_returns:
            self.global_return_norm.update(returns)
            returns = self.global_return_norm.normalize(returns).to(self.device)
            self.skip_norm_updates_iter += 1

        if bootstrap_value is not None:
            boot = bootstrap_value.to(self.device).detach().reshape(1, -1)
        else:
            boot = values[-1:].detach()
        values_next = torch.cat([values[1:], boot], dim=0)

        # APO one-step critic target (paper: V_hat = r - eta_hat + V(s'),
        # masked at terminal transitions).  eta_hat is subtracted ONCE, from
        # the reward term — never from the value output itself.
        td_target = rewards - mean_ema_reward + values_next * mask
        # Differential TD residual for the actor (gamma = 1 by construction).
        td_error = td_target - values

        # Average Value Constraint (paper): V_tilde = V_hat - nu * b, where b
        # is a persistent running mean of value predictions (EMA across
        # batches).  Average-reward values are defined only up to an
        # additive constant; this pins it.  b belongs ONLY in the critic
        # target — it must not enter the actor's TD residual.
        batch_value_mean = values.detach().mean()
        self.value_mean_ema = (1.0 - self.apo_alfa) * self.value_mean_ema \
            + self.apo_alfa * batch_value_mean
        critic_target = td_target - self.nu * self.value_mean_ema

        # Average-reward GAE (paper): lambda ALONE — no gamma in this
        # recursion.  gamma < 1 here would create a discounted hybrid
        # infinite-horizon policy); gamma only affects the legacy returns
        # above.
        advantages = torch.zeros_like(td_error, device=self.device)
        prev_adv = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            advantages[t] = td_error[t] + self.lambda_ * prev_adv * mask[t]
            prev_adv = advantages[t]
        # Do not backpropagate through the critic via the policy loss.
        advantages = advantages.detach()
        return critic_target, advantages, mean_ema_reward, td_error
    def learn(self, buffer: CappedRolloutBuffer, epochs: int = 4, batch_size: int = 256,
              bootstrap_value: torch.Tensor = None):
        """
        Perform PPO update using data from `buffer`.

        bootstrap_value: optional (N,) tensor with V(s_T) — the value of the
        state ONE STEP PAST the window end, so the window's last transition
        gets the exact target r - eta_hat + V(s_T).  When None, calculate_all
        falls back to the self-referential values[-1].
        """
        # print(f"Learn")
        # Retrieve rollout data
        data = buffer.get_and_reset()
        obs = data['obs'].to(self.device)
        actions = data['actions'].to(self.device)
        old_log_probs = data['log_probs'].to(self.device)
        values = data['values'].to(self.device)
        rewards = data['rewards'].to(self.device)
        terminated = data['terminated'].to(self.device)
        truncated = data['truncated'].to(self.device)
        # print("obs device:", obs.device)
        # print("actions device:", actions.device)
        # print("old_log_probs device:", old_log_probs.device)
        # print("values device:", values.device)
        # print("rewards device:", rewards.device)
        # print("terminated device:", terminated.device)
        # print("truncated device:", truncated.device)
        print(old_log_probs.shape)

        # Compute returns and advantages
        with torch.no_grad():
            # value_target = APO one-step constrained critic target
            # (r - eta_hat + V'*mask - nu*b); bootstrap_value = V(s_T)
            # completes the window's last transition.
            value_target, advantages, mean_ema_reward, td_error = self.calculate_all(
                rewards, values, torch.logical_or(terminated, truncated),
                bootstrap_value=bootstrap_value)
        # advantages = (advantages - advantages.mean()) / (advantages.std() + self.norm_eps)


        advantages = advantages.view(-1).detach()

        # Flatten time and batch dims: [T*N, ...]
        T, N = rewards.shape
        obs_flat = obs.view(T * N, -1)
        actions_flat = actions.view(-1)
        old_log_probs_flat = old_log_probs.view(-1).detach()
        values_flat = values.view(-1)

        dataset_size = T * N
        for epoch in range(epochs):
            # Random mini-batches
            idxs = torch.randperm(dataset_size, device=self.device)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                mb_idx = idxs[start:end]

                mb_obs = obs_flat[mb_idx]
                mb_actions = actions_flat[mb_idx]
                mb_old_logp = old_log_probs_flat[mb_idx]
                mb_val_tgt = value_target.view(-1)[mb_idx].detach()

                mb_advantages = advantages[mb_idx]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std().nan_to_num_(0.0) + self.norm_eps)
                
                # New policy distribution
                logits = self.policy(mb_obs)
                dist = torch.distributions.Categorical(logits=logits)
                mb_new_logp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Ratio for clipped surrogate
                ratio = (mb_new_logp - mb_old_logp).exp()
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                policy_loss = -torch.min(ratio * mb_advantages, clipped_ratio * mb_advantages).mean()
                entropy_loss = -self.entropy_coef * entropy

                # Value loss
                # print(f"mb_obs_shape: {mb_obs.shape}")
                mb_values = self.critic(mb_obs).squeeze(-1)


                # APO critic loss: MSE against the Average-Value-Constrained
                # one-step target (r - eta_hat + V'*mask - nu*b), built once
                # per learn batch in calculate_all.  (Replaces the old
                # discounted-returns MSE + adaptive apo_beta *
                # (mean(V) - eta)^2 penalty, which conflated eta_hat with the
                # paper's value-drift constraint b.)
                value_loss = nn.functional.mse_loss(mb_values, mb_val_tgt)

                # Optimize policy
                # print(f"policy_loss: {policy_loss:.5f} critic_loss: {value_loss:.5f}")
                (policy_loss + entropy_loss).backward()
                value_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
                self.optimPolicy.step()
                self.optimCritic.step()
                # Optimize critic
                self.optimCritic.zero_grad()    
                self.optimPolicy.zero_grad()


        # Clear buffer after learning
        # buffer.reset()
        self.optimCritic.zero_grad()    
        self.optimPolicy.zero_grad()
        
        # metrics:
        normalized_adv = (advantages - advantages.mean()) / (advantages.std() + self.norm_eps)
        min_adv = normalized_adv.min()
        max_adv = normalized_adv.max()
        # Explained variance of the value fit against the APO one-step
        # critic target: 1 - Var(target - V) / Var(target)
        with torch.no_grad():
            tgt_var = value_target.var().item()
            v_error_var = (value_target - values).pow(2).mean().item()
            explained_var = max(-1.0, min(1.0, 1.0 - v_error_var / max(tgt_var, 1e-8)))
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item(),
            'advantage_magnitude': (max_adv - min_adv).item(),
            'adv_mean_abs': advantages.abs().mean().item(),
            'value_explained_variance': explained_var

        }   


class Trainer:
    def __init__(self, policy: nn.Module, critic: nn.Module, envs: gymnasium.vector.VectorEnv):
        self.buffer: CappedRolloutBuffer = CappedRolloutBuffer(UPDATE_EVERY,N_ENVS,FLATTENED_OBS_DIM,torch.device('cpu'))
        self.policy: nn.Module = policy
        self.critic: nn.Module = critic
        self.active_device = torch.device('cuda')
        self.passive_device = torch.device('cuda')
        self.ppo = APO(policy, critic, global_reward_norm=RewardNormalizer(device=self.active_device))
        self.env = envs
        self.num_envs = self.env.num_envs
        self.total_steps = 0
        self.timesteps = 0
        self.num_updates = 0
        pass
    def sample_action_log_prob(self, logits):
        dist = torch.distributions.Categorical(logits=logits)
        sample = dist.sample()
        return sample, dist.log_prob(sample)
    def train(self, iter, timesteps, update_every):
        # debug
        env_total_walltime = 0
        learn_total_walltime = 0
        # end


        bar = tqdm(range(iter))
        scores = []

        for i in bar:
            self.buffer.get_and_reset()
            obs, info = self.env.reset()


            action_logits = self.policy.forward(torch.tensor(obs, device=self.active_device))
            value = self.critic.forward(torch.tensor(obs, device=self.active_device))
            info = {}
            score = np.zeros((self.num_envs))
            terminated_ = np.zeros((self.num_envs))
            truncated_ = np.zeros((self.num_envs))

            for t in range(timesteps):
                finished_episodes = np.where(np.logical_or(terminated_, truncated_))[0]
                
                if(len(score[finished_episodes]) > 0):
                    # print(f"f:  {finished_episodes}")
                    for k in finished_episodes:
                        # print(f"k: {k} score f:  {score[k]}")
                        scores.append(score[k])
                        score[k] = 0
                
                t0 = time.perf_counter()
                action_logits = self.policy.forward(torch.tensor(obs, device=self.active_device))
                value = self.critic.forward(torch.tensor(obs, device=self.active_device))

                action, action_log_prob = self.sample_action_log_prob(action_logits)
                action = action.to(self.passive_device)
                
                ac_t = action.cpu().detach().numpy()
                current_obs = obs.copy()
                obs, rew, terminated_, truncated_, info = self.env.step(ac_t)
                score += rew
                self.total_steps += self.num_envs
                self.buffer.add(current_obs, action.detach().cpu(), action_log_prob.detach().cpu(), value.detach().cpu().squeeze(-1), rew, terminated_, truncated_)
                env_total_walltime += time.perf_counter() - t0
                if t % update_every == 0 and t != 0:
                    t0 = time.perf_counter()
                    # V(s_T): value of the state ONE STEP PAST the window end
                    # (`obs` here is already the post-step next state), so the
                    # window's last transition gets the exact one-step target
                    # r - eta_hat + V(s_T) instead of the self-referential
                    # fallback.
                    with torch.no_grad():
                        bootstrap_value = self.critic.forward(
                            torch.tensor(obs, device=self.active_device)
                        ).detach().squeeze(-1)
                    metrics = self.ppo.learn(self.buffer, 4, 512, bootstrap_value=bootstrap_value)
                    learn_total_walltime += time.perf_counter() - t0
                    self.num_updates+=1
                    bar.set_postfix(
                            policy_loss= metrics["policy_loss"],
                            value_loss=metrics["value_loss"],
                            entropy= metrics["entropy"],
                            # adv mean < 0.2 => overfit
                            adv_mean_abs=metrics["adv_mean_abs"],
                            avg_score=np.flip(np.array(scores))[:100].mean(),
                            num_updates=self.num_updates,
                            total_steps=self.total_steps,
                            env_WCT=f"{(env_total_walltime/ (env_total_walltime+learn_total_walltime)):.2f}",
                            learn_WCT=f"{(learn_total_walltime/ (env_total_walltime+learn_total_walltime)):.2f}"
                    )
                    scores = scores[:-1000]
                    #
                    self.buffer.get_and_reset()
                    # sanity stuff
                    if self.num_updates % 1000 == 0:
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
    # Example usage inside learn:
    # buffer = RolloutBuffer(device)
    # for each step: buffer.add(obs, action, logp, value, reward, done)
    # data = buffer.get()
    # returns, advantages = self.calculate_all(data['rewards'], data['values'], data['dones'])
class SampleNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU6(),
            nn.Linear(128, 128),
            nn.ReLU6(),
            nn.Linear(128, 128),
            nn.ReLU6(),
            nn.Linear(128, out_dim)
        )
    def forward(self, x):
        return self.net(x)
policy = SampleNet(4, 2)
critic = SampleNet(4, 1)


if __name__ == "__main__":
    envs = gymnasium.make_vec("CartPole-v1", N_ENVS)
    trainer = Trainer(policy, critic, envs)
    trainer.train(10, 2**13, UPDATE_EVERY)

