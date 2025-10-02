class SandboxEnv:
    """Goal-conditioned environment for testing"""
    def __init__(self, state_dim: int = 10, action_dim: int = 10, seed: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.seed = seed
        np.random.seed(seed)
        self.state = None
        self.goal = None
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            np.random.seed(seed)
        self.state = np.random.uniform(-0.1, 0.1, self.state_dim)
        self.goal = np.random.uniform(-1, 1, self.state_dim)
        return self.state.copy(), self.goal.copy()
        
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        # Simple dynamics with momentum
        self.state = self.state + 0.1 * action
        self.state = np.clip(self.state, -2, 2)
        
        # Compute distance to goal
        distance = np.linalg.norm(self.state - self.goal)
        reward = -distance
        done = distance < 0.05
        
        info = {'distance': distance, 'achieved_goal': self.state.copy()}
        return self.state.copy(), reward, done, info
    
    def compute_reward(self, achieved_goal: np.ndarray, goal: np.ndarray, info: Dict) -> float:
        """Compute reward for arbitrary achieved_goal and goal (for HER)"""
        return -np.linalg.norm(achieved_goal - goal)
