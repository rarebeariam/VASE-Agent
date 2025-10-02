from dataclasses import dataclass

@dataclass
class VASEConfig:
    '''Configuration for VASE-Agent'''
    # Environment
    state_dim: int = 10
    action_dim: int = 10
    
    # Network dimensions
    latent_dim: int = 16
    hidden_dim: int = 64
    skill_dim: int = 8
    
    # Training
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate_policy: float = 1e-3
    learning_rate_critic: float = 1e-3
    learning_rate_world_model: float = 1e-4
    learning_rate_intrinsic: float = 1e-4
    
    # Rewards
    lambda_extrinsic: float = 1.0
    lambda_curiosity: float = 0.1
    lambda_novelty: float = 0.01
    lambda_skill: float = 0.1
    
    # Exploration
    exploration_noise: float = 0.2
    exploration_decay: float = 0.995
    min_exploration_noise: float = 0.01
    
    # HER
    k_her: int = 4
    her_strategy: str = "future"
    
    # Buffer
    buffer_size: int = 50000
    batch_size: int = 64
    min_buffer_size: int = 1000
    
    # Misc
    updates_per_step: int = 1
    seed: int = 42
