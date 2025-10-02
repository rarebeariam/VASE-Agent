class Encoder(nn.Module):
    """Encodes observations into latent representations"""
    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class RSSM(nn.Module):
    """Recurrent State-Space Model for world model"""
    def __init__(self, latent_dim: int, action_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Deterministic state model
        self.rnn = nn.GRUCell(latent_dim + action_dim, latent_dim)
        
        # Stochastic state model
        self.prior = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 2 * latent_dim)  # mean and logvar
        )
        
        self.posterior = nn.Sequential(
            nn.Linear(2 * latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 2 * latent_dim)  # mean and logvar
        )
    
    def forward(self, z: torch.Tensor, a: torch.Tensor, 
                h: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: current latent state
            a: action
            h: hidden state
        Returns:
            next_z_pred: predicted next latent state
            next_h: next hidden state
        """
        if h is None:
            h = torch.zeros(z.shape[0], self.latent_dim, device=z.device)
        
        # Update deterministic state
        x = torch.cat([z, a], dim=-1)
        h_next = self.rnn(x, h)
        
        # Predict stochastic state (prior)
        prior_params = self.prior(h_next)
        prior_mean, prior_logvar = torch.chunk(prior_params, 2, dim=-1)
        
        # Sample from prior
        z_next = self.reparameterize(prior_mean, prior_logvar)
        
        return z_next, h_next
    
    def compute_posterior(self, h: torch.Tensor, z_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior distribution given observation"""
        x = torch.cat([h, z_obs], dim=-1)
        posterior_params = self.posterior(x)
        post_mean, post_logvar = torch.chunk(posterior_params, 2, dim=-1)
        return post_mean, post_logvar
    
    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def kl_loss(self, post_mean: torch.Tensor, post_logvar: torch.Tensor,
                prior_mean: torch.Tensor, prior_logvar: torch.Tensor) -> torch.Tensor:
        """KL divergence between posterior and prior"""
        kl = 0.5 * (prior_logvar - post_logvar + 
                    (torch.exp(post_logvar) + (post_mean - prior_mean).pow(2)) / torch.exp(prior_logvar) - 1)
        return kl.sum(dim=-1).mean()

class Policy(nn.Module):
    """Goal-conditioned policy network"""
    def __init__(self, latent_dim: int, goal_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + goal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
    
    def forward(self, z: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, goal], dim=-1)
        return self.net(x)

class Critic(nn.Module):
    """Goal-conditioned Q-function"""
    def __init__(self, latent_dim: int, goal_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + goal_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, z: torch.Tensor, goal: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, goal, a], dim=-1)
        return self.net(x)
