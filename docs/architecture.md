# VASE-Agent Architecture

## Overview

VASE-Agent combines multiple state-of-the-art RL techniques:

### Core Components

1. **World Model (RSSM)**: Learns latent dynamics
2. **Actor-Critic**: Policy and value function
3. **HER**: Hindsight Experience Replay for goals
4. **Intrinsic Motivation**: ICM, RND, DIAYN

### Data Flow

```
Environment → Encoder → Latent State → Policy → Action
                ↓
         World Model (RSSM)
                ↓
         Intrinsic Rewards
                ↓
         Combined Reward → Critic → Update
```

## Safety & Accountability

- **Safety Shield**: Filters unsafe actions
- **Audit Log**: Cryptographic hash chain

## Performance

- **Profiler**: Component-wise timing
- **Dashboard**: Real-time visualization
