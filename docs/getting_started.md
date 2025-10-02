# Getting Started with VASE-Agent

## Installation

```bash
pip install vase-agent
```

## Quick Example

```python
from vase_agent import VASEAgent, VASEConfig, SandboxEnv

# Create environment
env = SandboxEnv(state_dim=10, action_dim=10)

# Configure agent
config = VASEConfig(
    latent_dim=16,
    skill_dim=8,
    k_her=4
)

# Train
agent = VASEAgent(env, config)
agent.train(num_episodes=100)
```

## Next Steps

- [Architecture Overview](architecture.md)
- [API Reference](api_reference.md)
- [Performance Tuning](performance_tuning.md)
