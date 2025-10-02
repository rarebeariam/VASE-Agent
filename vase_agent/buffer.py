class HERReplayBuffer:
    """Replay buffer with Hindsight Experience Replay"""
    def __init__(self, config: VASEConfig, env: SandboxEnv):
        self.config = config
        self.env = env
        self.episodes: deque = deque(maxlen=config.buffer_size // 50)
        self.current_episode = Episode()
        
    def start_episode(self, skill: int):
        """Start a new episode"""
        self.current_episode = Episode()
        self.current_episode.skill = skill
    
    def add_transition(self, transition: Transition):
        """Add transition to current episode"""
        self.current_episode.add(transition)
    
    def end_episode(self):
        """Store completed episode"""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode)
    
    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch with HER augmentation"""
        if len(self.episodes) == 0:
            return None
        
        transitions = []
        
        # Sample episodes
        n_episodes = min(batch_size, len(self.episodes))
        sampled_episodes = np.random.choice(self.episodes, n_episodes, replace=False)
        
        for episode in sampled_episodes:
            if len(episode.transitions) == 0:
                continue
            
            # Sample a transition from the episode
            t_idx = np.random.randint(len(episode.transitions))
            original_transition = episode.transitions[t_idx]
            
            # Add original transition
            transitions.append(original_transition)
            
            # HER: Create relabeled transitions
            for _ in range(self.config.k_her):
                her_transition = self._relabel_transition(
                    episode, t_idx, original_transition
                )
                if her_transition is not None:
                    transitions.append(her_transition)
        
        if len(transitions) == 0:
            return None
        
        # Convert to tensors
        return self._transitions_to_tensors(transitions)
    
    def _relabel_transition(self, episode: Episode, t_idx: int, 
                           transition: Transition) -> Optional[Transition]:
        """Relabel transition using HER strategy"""
        strategy = self.config.her_strategy
        
        if strategy == "future":
            # Sample future achieved goal from same episode
            if t_idx < len(episode.transitions) - 1:
                future_idx = np.random.randint(t_idx + 1, len(episode.transitions))
                new_goal = episode.transitions[future_idx].achieved_goal
            else:
                return None
        
        elif strategy == "final":
            # Use final achieved goal
            new_goal = episode.transitions[-1].achieved_goal
        
        elif strategy == "episode":
            # Sample any achieved goal from episode
            random_idx = np.random.randint(len(episode.transitions))
            new_goal = episode.transitions[random_idx].achieved_goal
        
        else:
            return None
        
        # Recompute reward with new goal
        new_reward = self.env.compute_reward(
            transition.achieved_goal, new_goal, {}
        )
        
        # Check if goal is achieved (for done flag)
        new_done = np.linalg.norm(transition.achieved_goal - new_goal) < 0.05
        
        return Transition(
            state=transition.state,
            action=transition.action,
            reward=new_reward,
            next_state=transition.next_state,
            done=new_done,
            skill=transition.skill,
            goal=new_goal,
            achieved_goal=transition.achieved_goal
        )
    
    def _transitions_to_tensors(self, transitions: List[Transition]) -> Tuple[torch.Tensor, ...]:
        """Convert transitions to tensor batch"""
        states = torch.stack([t.state for t in transitions])
        actions = torch.stack([t.action for t in transitions])
        rewards = torch.tensor([t.reward for t in transitions], dtype=torch.float32).unsqueeze(1)
        next_states = torch.stack([t.next_state for t in transitions])
        dones = torch.tensor([t.done for t in transitions], dtype=torch.float32).unsqueeze(1)
        skills = torch.tensor([t.skill for t in transitions], dtype=torch.long)
        goals = torch.stack([torch.tensor(t.goal, dtype=torch.float32) for t in transitions])
        
        return states, actions, rewards, next_states, dones, skills, goals
    
    def __len__(self):
        return sum(len(ep.transitions) for ep in self.episodes)
