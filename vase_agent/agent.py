class VASEAgent:
    """
    VASE: Variational Audit Safety Exploration Agent
    
    A unified framework combining:
    - World model (RSSM)
    - Goal-conditioned RL with HER
    - Triple exploration (ICM, RND, DIAYN)
    - Safety shielding
    - Cryptographic audit logging
    """
    def __init__(self, env: SandboxEnv, config: VASEConfig):
        self.env = env
        self.config = config
        
        # Set seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        
        # Initialize networks
        self.encoder = Encoder(config.state_dim, config.latent_dim, config.hidden_dim)
        self.rssm = RSSM(config.latent_dim, config.action_dim)
        self.policy = Policy(config.latent_dim, config.state_dim, config.action_dim, config.hidden_dim)
        self.critic = Critic(config.latent_dim, config.state_dim, config.action_dim, config.hidden_dim)
        self.critic_target = Critic(config.latent_dim, config.state_dim, config.action_dim, config.hidden_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Intrinsic motivation
        self.icm = ICM(config.latent_dim, config.action_dim, config.hidden_dim)
        self.rnd = RND(config.latent_dim, config.hidden_dim)
        self.diayn = DIAYN(config.latent_dim, config.skill_dim, config.hidden_dim)
        
        # Safety and accountability
        self.shield = SafetyShield(config)
        self.audit_log = AuditLog()
        
        # Replay buffer
        self.buffer = HERReplayBuffer(config, env)
        
        # Optimizers
        self.opt_world_model = optim.Adam(
            list(self.encoder.parameters()) + list(self.rssm.parameters()),
            lr=config.learning_rate_world_model
        )
        self.opt_policy = optim.Adam(self.policy.parameters(), lr=config.learning_rate_policy)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=config.learning_rate_critic)
        self.opt_icm = optim.Adam(self.icm.parameters(), lr=config.learning_rate_intrinsic)
        self.opt_rnd = optim.Adam(self.rnd.predictor.parameters(), lr=config.learning_rate_intrinsic)
        self.opt_diayn = optim.Adam(self.diayn.parameters(), lr=config.learning_rate_intrinsic)
        
        # Training state
        self.total_steps = 0
        self.exploration_noise = config.exploration_noise
        
    def select_action(self, state: np.ndarray, goal: np.ndarray, 
                     skill: int, training: bool = True) -> np.ndarray:
        """Select action using current policy"""
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            goal_tensor = torch.tensor(goal, dtype=torch.float32).unsqueeze(0)
            
            z = self.encoder(state_tensor)
            action = self.policy(z, goal_tensor).squeeze(0).numpy()
            
            # Add exploration noise during training
            if training:
                noise = np.random.normal(0, self.exploration_noise, size=action.shape)
                action = action + noise
                action = np.clip(action, -1.0, 1.0)
        
        return action
    
    def compute_intrinsic_rewards(self, z: torch.Tensor, z_next: torch.Tensor,
                                  action: torch.Tensor, skill: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute all intrinsic rewards"""
        # ICM: Curiosity through prediction error
        _, _, reward_curiosity = self.icm(z.detach(), z_next.detach(), action)
        
        # RND: Novelty through random network distillation
        _, reward_novelty = self.rnd(z_next.detach())
        
        # DIAYN: Skill diversity
        _, reward_skill = self.diayn(z_next.detach(), skill)
        
        # Normalize rewards to similar scales
        reward_curiosity = reward_curiosity / (reward_curiosity.mean() + 1e-8)
        reward_novelty = reward_novelty / (reward_novelty.mean() + 1e-8)
        
        return {
            'curiosity': reward_curiosity,
            'novelty': reward_novelty,
            'skill': reward_skill
        }
    
    def update_networks(self, batch: Tuple[torch.Tensor, ...]) -> Dict[str, float]:
        """Update all networks"""
        states, actions, rewards, next_states, dones, skills, goals = batch
        
        # Encode states
        z = self.encoder(states)
        z_next = self.encoder(next_states)
        
        losses = {}
        
        # === 1. Update Intrinsic Motivation Modules ===
        
        # ICM update
        loss_inv, loss_fwd, _ = self.icm(z.detach(), z_next.detach(), actions)
        loss_icm = loss_inv + loss_fwd
        self.opt_icm.zero_grad()
        loss_icm.backward()
        self.opt_icm.step()
        losses['icm'] = loss_icm.item()
        
        # RND update
        loss_rnd, _ = self.rnd(z_next.detach())
        self.opt_rnd.zero_grad()
        loss_rnd.backward()
        self.opt_rnd.step()
        losses['rnd'] = loss_rnd.item()
        
        # DIAYN update
        loss_diayn, _ = self.diayn(z_next.detach(), skills)
        self.opt_diayn.zero_grad()
        loss_diayn.backward()
        self.opt_diayn.step()
        losses['diayn'] = loss_diayn.item()
        
        # === 2. Compute Total Reward (Extrinsic + Intrinsic) ===
        intrinsic_rewards = self.compute_intrinsic_rewards(z, z_next, actions, skills)
        
        total_reward = (
            self.config.lambda_extrinsic * rewards +
            self.config.lambda_curiosity * intrinsic_rewards['curiosity'].unsqueeze(1) +
            self.config.lambda_novelty * intrinsic_rewards['novelty'].unsqueeze(1) +
            self.config.lambda_skill * intrinsic_rewards['skill'].unsqueeze(1)
        )
        
        # === 3. Update Critic ===
        with torch.no_grad():
            next_z = self.encoder(next_states)
            next_actions = self.policy(next_z, goals)
            target_q = self.critic_target(next_z, goals, next_actions)
            target_value = total_reward + self.config.gamma * target_q * (1 - dones)
        
        current_q = self.critic(z, goals, actions)
        loss_critic = F.mse_loss(current_q, target_value)
        
        self.opt_critic.zero_grad()
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.opt_critic.step()
        losses['critic'] = loss_critic.item()
        
        # === 4. Update Policy ===
        z = self.encoder(states)  # Re-encode to allow gradients
        policy_actions = self.policy(z, goals)
        loss_policy = -self.critic(z, goals, policy_actions).mean()
        
        self.opt_policy.zero_grad()
        self.opt_world_model.zero_grad()
        loss_policy.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
        self.opt_policy.step()
        self.opt_world_model.step()
        losses['policy'] = loss_policy.item()
        
        # === 5. Update World Model (RSSM) ===
        # Train RSSM to predict next latent state
        z = self.encoder(states)
        z_next_actual = self.encoder(next_states).detach()
        
        z_next_pred, _ = self.rssm(z, actions)
        loss_world_model = F.mse_loss(z_next_pred, z_next_actual)
        
        self.opt_world_model.zero_grad()
        loss_world_model.backward()
        self.opt_world_model.step()
        losses['world_model'] = loss_world_model.item()
        
        # === 6. Soft Update Target Networks ===
        self._soft_update_target()
        
        return losses
    
    def _soft_update_target(self):
        """Soft update of target critic network"""
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1.0 - self.config.tau) * target_param.data
            )
    
    def train_episode(self, episode_num: int, max_steps: int = 100) -> Dict[str, float]:
        """Train for one episode"""
        # Reset environment
        state, goal = self.env.reset()
        
        # Sample skill for entire episode (DIAYN requirement)
        skill = self.diayn.sample_skill()[0]
        
        # Start new episode in buffer
        self.buffer.start_episode(skill)
        
        episode_reward = 0.0
        episode_steps = 0
        
        for step in range(max_steps):
            # Select action
            action = self.select_action(state, goal, skill, training=True)
            
            # Apply safety shield
            safe_action = self.shield.filter_action(state, action)
            
            # Environment step
            next_state, reward_ext, done, info = self.env.step(safe_action)
            achieved_goal = info.get('achieved_goal', next_state.copy())
            
            # Store transition
            transition = Transition(
                state=torch.tensor(state, dtype=torch.float32),
                action=torch.tensor(safe_action, dtype=torch.float32),
                reward=reward_ext,
                next_state=torch.tensor(next_state, dtype=torch.float32),
                done=done,
                skill=skill,
                goal=goal.copy(),
                achieved_goal=achieved_goal
            )
            self.buffer.add_transition(transition)
            
            # Audit logging
            self.audit_log.log_transition(
                episode=episode_num,
                step=step,
                state=state,
                action=safe_action,
                reward=reward_ext,
                next_state=next_state,
                metadata={'skill': int(skill), 'goal': goal.tolist()}
            )
            
            episode_reward += reward_ext
            episode_steps += 1
            self.total_steps += 1
            
            # Update networks
            if len(self.buffer) >= self.config.min_buffer_size:
                for _ in range(self.config.updates_per_step):
                    batch = self.buffer.sample_batch(self.config.batch_size)
                    if batch is not None:
                        losses = self.update_networks(batch)
            
            # Next state
            state = next_state
            
            if done:
                break
        
        # End episode
        self.buffer.end_episode()
        
        # Decay exploration
        self.exploration_noise = max(
            self.config.min_exploration_noise,
            self.exploration_noise * self.config.exploration_decay
        )
        
        return {
            'episode_reward': episode_reward,
            'episode_steps': episode_steps,
            'exploration_noise': self.exploration_noise,
            'buffer_size': len(self.buffer),
            'total_steps': self.total_steps
        }
    
    def train(self, num_episodes: int, max_steps_per_episode: int = 100) -> List[Dict]:
        """Train agent for multiple episodes"""
        print(f"Starting VASE-Agent training for {num_episodes} episodes...")
        print(f"Config: {self.config}\n")
        
        training_history = []
        
        for episode in range(num_episodes):
            episode_stats = self.train_episode(episode, max_steps_per_episode)
            training_history.append(episode_stats)
            
            # Print progress
            if (episode + 1) % 10 == 0 or episode == 0:
                print(f"Episode {episode + 1}/{num_episodes} | "
                      f"Reward: {episode_stats['episode_reward']:.2f} | "
                      f"Steps: {episode_stats['episode_steps']} | "
                      f"Buffer: {episode_stats['buffer_size']} | "
                      f"Exploration: {episode_stats['exploration_noise']:.4f}")
        
        # Verify audit log
        print("\n" + "="*70)
        print("Training complete. Verifying audit log integrity...")
        if self.audit_log.verify_integrity():
            print("✅ Audit log verification: PASSED")
            print(f"   Total logged transitions: {len(self.audit_log.chain)}")
        else:
            print("❌ Audit log verification: FAILED")
        
        print(f"\nSafety shield interventions: {self.shield.violation_count}")
        print("="*70)
        
        return training_history
    
    def evaluate(self, num_episodes: int = 10, max_steps: int = 100, 
                 render: bool = False) -> Dict[str, float]:
        """Evaluate agent performance"""
        total_rewards = []
        success_count = 0
        
        for episode in range(num_episodes):
            state, goal = self.env.reset()
            skill = self.diayn.sample_skill()[0]
            
            episode_reward = 0.0
            
            for step in range(max_steps):
                action = self.select_action(state, goal, skill, training=False)
                next_state, reward, done, info = self.env.step(action)
                
                episode_reward += reward
                state = next_state
                
                if done:
                    success_count += 1
                    break
            
            total_rewards.append(episode_reward)
        
        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'success_rate': success_count / num_episodes,
            'episodes': num_episodes
        }
    
    def save(self, filepath: str):
        """Save agent state"""
        torch.save({
            'encoder': self.encoder.state_dict(),
            'rssm': self.rssm.state_dict(),
            'policy': self.policy.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'icm': self.icm.state_dict(),
            'rnd': self.rnd.state_dict(),
            'diayn': self.diayn.state_dict(),
            'config': self.config,
            'total_steps': self.total_steps,
            'exploration_noise': self.exploration_noise
        }, filepath)
        
        # Save audit log separately
        self.audit_log.save(filepath.replace('.pt', '_audit.json'))
        print(f"Agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load agent state"""
        checkpoint = torch.load(filepath)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.rssm.load_state_dict(checkpoint['rssm'])
        self.policy.load_state_dict(checkpoint['policy'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.icm.load_state_dict(checkpoint['icm'])
        self.rnd.load_state_dict(checkpoint['rnd'])
        self.diayn.load_state_dict(checkpoint['diayn'])
        self.total_steps = checkpoint['total_steps']
        self.exploration_noise = checkpoint['exploration_noise']
        print(f"Agent loaded from {filepath}")
