from collections import deque
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Implementation of Deep Deterministic Policy Gradients (DDPG)
# Paper: https://arxiv.org/abs/1509.02971
# [Not the implementation used in the TD3 paper]


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, action_dim)
        
        self.max_action = max_action

    
    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        self.l1 = nn.Linear(state_dim, 400)
        self.l2 = nn.Linear(400 + action_dim, 300)
        self.l3 = nn.Linear(300, 1)


    def forward(self, state, action):
        q = F.relu(self.l1(state))
        q = F.relu(self.l2(torch.cat([q, action], 1)))
        return self.l3(q)


class RPI_DDPG(object):
    def __init__(self, state_dim, action_dim, max_action, discount=0.99, tau=0.001, 
        c=1.0,
        lambda1=10.0,
        lambda2=1.0,
        r_min=1.0,
        device="cpu",
        n_window_size=100,
        target_satisfaction_rate=0.50,
        lambda_update_frequency=100,
        lambda_scale_up_factor=1.1,
        lambda_scale_down_factor=0.9,
        lambda_min=0.001,
        lambda_max=100.0,
        lr_actor=1e-4,
        lr_critic=1e-3
        ):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic, weight_decay=1e-2)

        self.discount = discount
        self.tau = tau
        
        self.c = c
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.r_min = r_min
        
        # Hyperparameters for the SMA logic
        self.n_window_size = n_window_size
        self.target_satisfaction_rate = target_satisfaction_rate
        self.lambda_update_frequency = lambda_update_frequency
        self.lambda_scale_up_factor = lambda_scale_up_factor
        self.lambda_scale_down_factor = lambda_scale_down_factor
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max

        # State variables for the SMA logic
        self.policy_updates = 0
        self.satisfaction_history = deque(maxlen=self.n_window_size)
        self.satisfaction_history.extend([self.target_satisfaction_rate] * self.n_window_size)

        self.device = device


    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()


    def train(self, replay_buffer, batch_size=64, t=None):
        # Sample replay buffer 
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        # Compute the target Q value
        target_Q = self.critic_target(next_state, self.actor_target(next_state))
        target_Q = reward + (not_done * self.discount * target_Q).detach()

        # Get current Q estimate
        current_Q = self.critic(state, action)


        # Scaling lambda1 based on constraint satisfaction
        # 1. Update the Deque (Sliding Window Logic)
        with torch.no_grad():
            violations = (current_Q > target_Q).float()
            current_batch_satisfaction_rate = 1.0 - torch.mean(violations)

        # Add to history (deque automatically handles size)
        self.satisfaction_history.append(current_batch_satisfaction_rate.item())

        # Increment train step counter
        self.policy_updates += 1

        # 2. Update Dynamic Lambda 
        if self.policy_updates % self.lambda_update_frequency == 0:
            current_avg_satisfaction = np.mean(self.satisfaction_history)
            
            if current_avg_satisfaction < self.target_satisfaction_rate:
                # Constraints are being violated, increase penalty strength
                self.lambda1 *= self.lambda_scale_up_factor
            else:
                # Constraints are being met, decrease penalty to allow "move up"
                self.lambda1 *= self.lambda_scale_down_factor
            
            # Clamp the value to stay in a reasonable range
            self.lambda1 = max(self.lambda_min, min(self.lambda1, self.lambda_max))
            
        # Compute critic loss
        msbe_loss = F.mse_loss(current_Q, target_Q)
        critic_loss = msbe_loss + (self.lambda1 * F.relu(current_Q - target_Q)).mean() 
        
        with torch.no_grad():
            log_data = {
                # dynamic rpi_lambda1_dynamic
                "train/rpi_lambda1_dynamic": self.lambda1,
                # Loss terms
                "train/msbe_loss": msbe_loss.item(),
                "train/critic_loss": critic_loss.item(), 
                
                # Q-value statistics
                "train/q_values_mean": current_Q.mean().item(),
                "train/q_values_std": current_Q.std().item(),
                "train/q_values_min": current_Q.min().item(),
                "train/q_values_max": current_Q.max().item(),
                
                # target_Q statistics  
                "train/target_Q_mean": target_Q.mean().item(),
                "train/target_Q_std": target_Q.std().item(),
                "train/target_Q_min": target_Q.min().item(),
                "train/target_Q_max": target_Q.max().item(),
                
                # TD error statistics
                "train/td_error_mean": (current_Q - target_Q).mean().item(),
                "train/td_error_std": (current_Q - target_Q).std().item(),
                "train/td_error_abs_mean": torch.abs(current_Q - target_Q).mean().item(),
                
                # RPI-specific metrics
                "train/overestimation_count": (current_Q > target_Q).sum().item(),
                "train/underestimation_count": (current_Q < target_Q).sum().item(),
                "train/below_rmin_count": (current_Q < self.r_min).sum().item(),
                
                # Reward statistics from current batch
                "train/reward_mean": reward.mean().item(),
                "train/reward_std": reward.std().item(),
                
                # ReLU activations (how much each penalty term is actually contributing)
                "train/relu_overestimation_mean": F.relu(current_Q - target_Q).mean().item(),
                "train/relu_underestimation_mean": F.relu(self.r_min - current_Q).mean().item(),
                
            }
        

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Compute actor loss
        actor_loss = -self.critic(state, self.actor(state)).mean()
        
        # Optimize the actor 
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update the frozen target models
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return log_data


    def save(self, filename):
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.critic_optimizer.state_dict(), filename + "_critic_optimizer")
        
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")


    def load(self, filename):
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.critic_optimizer.load_state_dict(torch.load(filename + "_critic_optimizer"))
        self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        self.actor_target = copy.deepcopy(self.actor)
        