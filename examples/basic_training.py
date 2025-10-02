from vase_agent import VASEAgent, VASEConfig, SandboxEnv

def main():
    env = SandboxEnv(state_dim=10, action_dim=10, seed=42)
    config = VASEConfig(
        latent_dim=16,
        skill_dim=8,
        batch_size=64,
        k_her=4,
    )
    
    agent = VASEAgent(env, config)
    agent.train(num_episodes=100, max_steps_per_episode=50)
    agent.save('checkpoints/basic_agent.pt')
    
    eval_stats = agent.evaluate(num_episodes=20)
    print(f"Mean Reward: {eval_stats['mean_reward']:.2f}")
    print(f"Success Rate: {eval_stats['success_rate']*100:.1f}%")

if __name__ == "__main__":
    main()
