class ICM(nn.Module):
    """Intrinsic Curiosity Module"""
    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        # Inverse model: predicts action from state transitions
        self.inverse_model = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Forward model: predicts next state from current state and action
        self.forward_model = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def forward(self, z: torch.Tensor, z_next: torch.Tensor, 
                action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Inverse model loss
        pred_action = self.inverse_model(torch.cat([z, z_next], dim=-1))
        loss_inverse = F.mse_loss(pred_action, action)
        
        # Forward model loss and intrinsic reward
        pred_z_next = self.forward_model(torch.cat([z, action], dim=-1))
        forward_error = (pred_z_next - z_next).pow(2).sum(dim=-1)
        loss_forward = forward_error.mean()
        
        # Intrinsic reward is prediction error
        reward_curiosity = forward_error.detach()
        
        return loss_inverse, loss_forward, reward_curiosity

class RND(nn.Module):
    """Random Network Distillation for novelty"""
    def __init__(self, latent_dim: int, hidden_dim: int = 64, output_dim: int = 32):
        super().__init__()
        # Fixed random target network
        self.target = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Trainable predictor network
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Freeze target network
        for param in self.target.parameters():
            param.requires_grad = False
    
    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            target_features = self.target(z)
        
        predicted_features = self.predictor(z)
        
        # Prediction error as novelty measure
        prediction_error = (predicted_features - target_features).pow(2).sum(dim=-1)
        loss = prediction_error.mean()
        reward_novelty = prediction_error.detach()
        
        return loss, reward_novelty

class DIAYN(nn.Module):
    """Diversity is All You Need - skill discovery"""
    def __init__(self, latent_dim: int, skill_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.skill_dim = skill_dim
        
        # Discriminator: predicts skill from state
        self.discriminator = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, skill_dim)
        )
    
    def forward(self, z: torch.Tensor, skill: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: latent state
            skill: skill index
        Returns:
            loss: discriminator loss
            reward: skill-based intrinsic reward
        """
        logits = self.discriminator(z)
        loss = F.cross_entropy(logits, skill)
        
        # Reward: log p(s|z) - log p(s)
        log_probs = F.log_softmax(logits, dim=-1)
        skill_log_prob = log_probs.gather(1, skill.unsqueeze(1)).squeeze(1)
        uniform_log_prob = -np.log(self.skill_dim)
        reward_skill = (skill_log_prob - uniform_log_prob).detach()
        
        return loss, reward_skill
    
    def sample_skill(self, batch_size: int = 1) -> int:
        """Sample a random skill"""
        return np.random.randint(0, self.skill_dim, size=batch_size)
