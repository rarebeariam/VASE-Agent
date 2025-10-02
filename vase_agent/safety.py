class SafetyShield:
    """Safety constraint enforcement"""
    def __init__(self, config: VASEConfig):
        self.config = config
        self.action_bound = 1.0
        self.violation_count = 0
    
    def filter_action(self, state: np.ndarray, action: np.ndarray, 
                      next_state_pred: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply safety constraints to action
        
        For demonstration: clips actions and checks state bounds
        In practice: implement domain-specific safety constraints
        """
        # Clip actions to valid range
        safe_action = np.clip(action, -self.action_bound, self.action_bound)
        
        # Check if action would violate state constraints
        if next_state_pred is not None:
            if np.any(np.abs(next_state_pred) > 2.0):
                # Scale down action if it would lead to unsafe state
                safe_action = safe_action * 0.5
                self.violation_count += 1
        
        return safe_action
    
    def check_safety(self, state: np.ndarray, action: np.ndarray, 
                     next_state: np.ndarray) -> bool:
        """Check if transition violates safety constraints"""
        # Example: check if state is within bounds
        return np.all(np.abs(next_state) <= 2.0)
