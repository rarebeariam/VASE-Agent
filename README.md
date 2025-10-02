# VASE-Agent 🧠

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)

**VASE**: **V**ariational **A**udit **S**afety **E**xploration Agent

A state-of-the-art, goal-conditioned Reinforcement Learning framework.

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/VASE-Agent.git
cd VASE-Agent

# Install dependencies
pip install -e .

# Run basic training
python examples/basic_training.py

# Launch dashboard (optional)
python backend/server.py
cd frontend && npm install && npm start
```

## 🎯 Features

- 🌍 **World Model (RSSM)** for sample efficiency
- 🎯 **Hindsight Experience Replay** for goal learning  
- 🔍 **Triple Exploration** (ICM, RND, DIAYN)
- 🛡️ **Safety Shielding** for constraint enforcement
- 📜 **Cryptographic Audit Log** for accountability
- 📊 **Real-time Dashboard** for monitoring
- ⚡ **Performance Profiler** for optimization

## 📖 Documentation

- [Getting Started](docs/getting_started.md)
- [Architecture](docs/architecture.md)
- [API Reference](docs/api_reference.md)

## 🎓 Example

```python
from vase_agent import VASEAgent, VASEConfig, SandboxEnv

env = SandboxEnv(state_dim=10, action_dim=10)
config = VASEConfig(k_her=4, lambda_curiosity=0.1)

agent = VASEAgent(env, config)
agent.train(num_episodes=100)
agent.save('checkpoints/my_agent.pt')
```

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📝 Citation

```bibtex
@software{vase_agent_2024,
  title={VASE-Agent: A Unified Framework for Safe RL},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/VASE-Agent}
}
```

## 📜 License

MIT License - see [LICENSE](LICENSE)

## 🙏 Acknowledgments

Built with inspiration from Dreamer, HER, ICM, RND, and DIAYN papers.

---

Made with ❤️ by the VASE-Agent team
