import pytest
from vase_agent import VASEAgent, VASEConfig, SandboxEnv

def test_agent_initialization():
    env = SandboxEnv()
    config = VASEConfig()
    agent = VASEAgent(env, config)
    assert agent is not None

def test_agent_training():
    env = SandboxEnv()
    config = VASEConfig()
    agent = VASEAgent(env, config)
    agent.train(num_episodes=2, max_steps_per_episode=10)
    assert len(agent.buffer) > 0
