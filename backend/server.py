"""
VASE-Agent Backend Server with Real-time WebSocket Updates
Integrates with the React dashboard for live training monitoring

Installation:
pip install flask flask-socketio flask-cors python-socketio eventlet
"""

from flask import Flask, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import threading
import time
import json
import numpy as np
import torch
from dataclasses import asdict
from typing import Dict, Optional
import logging

# Import your VASE agent (assuming the refactored code is in vase_agent.py)
# from vase_agent import VASEAgent, VASEConfig, SandboxEnv

# ============================================================================
# Flask App Configuration
# ============================================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'vase-agent-secret-key'
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Global State Management
# ============================================================================
class TrainingManager:
    """Manages training state and agent lifecycle"""
    
    def __init__(self):
        self.agent: Optional['VASEAgent'] = None
        self.env: Optional['SandboxEnv'] = None
        self.config: Optional['VASEConfig'] = None
        self.is_training = False
        self.training_thread: Optional[threading.Thread] = None
        self.current_episode = 0
        self.should_stop = False
        self.training_history = []
        
    def initialize_agent(self, config_dict: Dict):
        """Initialize agent with given configuration"""
        try:
            # Import here to avoid circular imports
            from vase_agent import VASEAgent, VASEConfig, SandboxEnv
            
            # Create config from dictionary
            self.config = VASEConfig(**config_dict)
            
            # Create environment and agent
            self.env = SandboxEnv(
                state_dim=self.config.state_dim,
                action_dim=self.config.action_dim,
                seed=self.config.seed
            )
            self.agent = VASEAgent(self.env, self.config)
            
            logger.info(f"Agent initialized successfully with config: {config_dict}")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            return False
    
    def start_training(self, num_episodes: int, max_steps: int):
        """Start training in a separate thread"""
        if self.is_training:
            logger.warning("Training already in progress")
            return False
        
        if self.agent is None:
            logger.error("Agent not initialized")
            return False
        
        self.is_training = True
        self.should_stop = False
        self.current_episode = 0
        self.training_history = []
        
        self.training_thread = threading.Thread(
            target=self._training_loop,
            args=(num_episodes, max_steps),
            daemon=True
        )
        self.training_thread.start()
        logger.info(f"Training started: {num_episodes} episodes, {max_steps} steps each")
        return True
    
    def stop_training(self):
        """Stop training gracefully"""
        if not self.is_training:
            return False
        
        self.should_stop = True
        logger.info("Training stop requested")
        return True
    
    def _training_loop(self, num_episodes: int, max_steps: int):
        """Main training loop with real-time updates"""
        try:
            for episode in range(num_episodes):
                if self.should_stop:
                    break
                
                self.current_episode = episode + 1
                
                # Run one episode
                episode_stats = self._train_episode(episode, max_steps)
                
                # Store history
                self.training_history.append(episode_stats)
                
                # Emit update to frontend
                socketio.emit('training_update', {
                    'episode': episode + 1,
                    'total_episodes': num_episodes,
                    'stats': episode_stats,
                    'status': 'training'
                })
                
                # Small delay to prevent overwhelming the frontend
                time.sleep(0.1)
            
            # Training completed
            self.is_training = False
            
            # Send completion event
            socketio.emit('training_complete', {
                'total_episodes': num_episodes,
                'final_stats': self.training_history[-1] if self.training_history else {},
                'history': self.training_history[-100:]  # Send last 100 episodes
            })
            
            logger.info("Training completed successfully")
            
        except Exception as e:
            logger.error(f"Error in training loop: {e}")
            self.is_training = False
            socketio.emit('training_error', {'error': str(e)})
    
    def _train_episode(self, episode_num: int, max_steps: int) -> Dict:
        """Train one episode and return metrics"""
        # Reset environment
        state, goal = self.agent.env.reset()
        
        # Sample skill for entire episode
        skill = self.agent.diayn.sample_skill()[0]
        
        # Start episode in buffer
        self.agent.buffer.start_episode(skill)
        
        episode_reward = 0.0
        episode_steps = 0
        component_losses = {
            'encoder': 0.0,
            'rssm': 0.0,
            'icm': 0.0,
            'rnd': 0.0,
            'diayn': 0.0,
            'policy': 0.0,
            'critic': 0.0
        }
        safety_interventions = 0
        intrinsic_rewards = {
            'curiosity': 0.0,
            'novelty': 0.0,
            'skill': 0.0
        }
        
        for step in range(max_steps):
            # Select action
            action = self.agent.select_action(state, goal, skill, training=True)
            
            # Apply safety shield
            safe_action = self.agent.shield.filter_action(state, action)
            if not np.allclose(action, safe_action):
                safety_interventions += 1
            
            # Environment step
            next_state, reward_ext, done, info = self.agent.env.step(safe_action)
            achieved_goal = info.get('achieved_goal', next_state.copy())
            
            # Store transition
            from vase_agent import Transition
            transition = Transition(
                state=torch.tensor(state, dtype=torch.float32),
                action=torch.tensor(safe_action, dtype=torch.float32),
                reward=reward_ext,
                next_state=torch.tensor(next_state, dtype=torch.float32),
                done=done,
                skill=skill,
                goal=goal.copy(),
                achieved_goal=achieved_goal
            )
            self.agent.buffer.add_transition(transition)
            
            # Audit logging
            self.agent.audit_log.log_transition(
                episode=episode_num,
                step=step,
                state=state,
                action=safe_action,
                reward=reward_ext,
                next_state=next_state,
                metadata={'skill': int(skill), 'goal': goal.tolist()}
            )
            
            episode_reward += reward_ext
            episode_steps += 1
            self.agent.total_steps += 1
            
            # Update networks
            if len(self.agent.buffer) >= self.agent.config.min_buffer_size:
                for _ in range(self.agent.config.updates_per_step):
                    batch = self.agent.buffer.sample_batch(self.agent.config.batch_size)
                    if batch is not None:
                        losses = self.agent.update_networks(batch)
                        
                        # Accumulate losses for averaging
                        for key, value in losses.items():
                            if key in component_losses:
                                component_losses[key] = value
                        
                        # Get intrinsic rewards (for the last batch)
                        states, _, _, next_states, _, skills_batch, _ = batch
                        z = self.agent.encoder(states)
                        z_next = self.agent.encoder(next_states)
                        intrinsic = self.agent.compute_intrinsic_rewards(
                            z, z_next, self.agent.policy(z, torch.tensor(goal).unsqueeze(0)), skills_batch
                        )
                        intrinsic_rewards['curiosity'] = intrinsic['curiosity'].mean().item()
                        intrinsic_rewards['novelty'] = intrinsic['novelty'].mean().item()
                        intrinsic_rewards['skill'] = intrinsic['skill'].mean().item()
            
            # Emit real-time step update (every 10 steps to reduce bandwidth)
            if step % 10 == 0:
                socketio.emit('step_update', {
                    'episode': episode_num + 1,
                    'step': step,
                    'reward': episode_reward,
                    'state': state.tolist(),
                    'goal': goal.tolist(),
                    'action': safe_action.tolist(),
                    'distance': np.linalg.norm(state - goal)
                })
            
            state = next_state
            
            if done:
                break
        
        # End episode
        self.agent.buffer.end_episode()
        
        # Decay exploration
        self.agent.exploration_noise = max(
            self.agent.config.min_exploration_noise,
            self.agent.exploration_noise * self.agent.config.exploration_decay
        )
        
        # Compute success (goal reached)
        final_distance = np.linalg.norm(state - goal)
        success = final_distance < 0.05
        
        # Return comprehensive episode statistics
        return {
            'episode': episode_num + 1,
            'reward': float(episode_reward),
            'steps': episode_steps,
            'success': bool(success),
            'final_distance': float(final_distance),
            'buffer_size': len(self.agent.buffer),
            'exploration_noise': float(self.agent.exploration_noise),
            'safety_interventions': safety_interventions,
            'component_losses': component_losses,
            'intrinsic_rewards': intrinsic_rewards,
            'total_steps': self.agent.total_steps,
            'audit_log_entries': len(self.agent.audit_log.chain)
        }
    
    def get_status(self) -> Dict:
        """Get current training status"""
        return {
            'is_training': self.is_training,
            'current_episode': self.current_episode,
            'agent_initialized': self.agent is not None,
            'total_steps': self.agent.total_steps if self.agent else 0,
            'buffer_size': len(self.agent.buffer) if self.agent else 0,
            'config': asdict(self.config) if self.config else None
        }

# Global training manager instance
training_manager = TrainingManager()

# ============================================================================
# REST API Endpoints
# ============================================================================

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current training status"""
    return jsonify(training_manager.get_status())

@app.route('/api/config', methods=['GET'])
def get_config():
    """Get current configuration"""
    if training_manager.config:
        return jsonify(asdict(training_manager.config))
    return jsonify({'error': 'Agent not initialized'}), 400

@app.route('/api/config', methods=['POST'])
def update_config():
    """Update configuration (only when not training)"""
    if training_manager.is_training:
        return jsonify({'error': 'Cannot update config during training'}), 400
    
    config_dict = request.json
    if training_manager.initialize_agent(config_dict):
        return jsonify({'success': True, 'message': 'Agent initialized with new config'})
    return jsonify({'error': 'Failed to initialize agent'}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get training history"""
    limit = request.args.get('limit', 100, type=int)
    return jsonify({
        'history': training_manager.training_history[-limit:],
        'total_episodes': len(training_manager.training_history)
    })

@app.route('/api/evaluate', methods=['POST'])
def evaluate():
    """Run evaluation episodes"""
    if training_manager.agent is None:
        return jsonify({'error': 'Agent not initialized'}), 400
    
    if training_manager.is_training:
        return jsonify({'error': 'Cannot evaluate during training'}), 400
    
    num_episodes = request.json.get('num_episodes', 10)
    max_steps = request.json.get('max_steps', 100)
    
    try:
        eval_stats = training_manager.agent.evaluate(
            num_episodes=num_episodes,
            max_steps=max_steps
        )
        return jsonify(eval_stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/save', methods=['POST'])
def save_agent():
    """Save agent checkpoint"""
    if training_manager.agent is None:
        return jsonify({'error': 'Agent not initialized'}), 400
    
    filepath = request.json.get('filepath', 'vase_agent_checkpoint.pt')
    
    try:
        training_manager.agent.save(filepath)
        return jsonify({'success': True, 'filepath': filepath})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/load', methods=['POST'])
def load_agent():
    """Load agent checkpoint"""
    if training_manager.is_training:
        return jsonify({'error': 'Cannot load during training'}), 400
    
    filepath = request.json.get('filepath', 'vase_agent_checkpoint.pt')
    
    try:
        if training_manager.agent is None:
            # Initialize with default config first
            default_config = {
                'state_dim': 10,
                'action_dim': 10,
                'latent_dim': 16,
                'skill_dim': 8,
                'seed': 42
            }
            training_manager.initialize_agent(default_config)
        
        training_manager.agent.load(filepath)
        return jsonify({'success': True, 'filepath': filepath})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/audit-log', methods=['GET'])
def get_audit_log():
    """Get audit log entries"""
    if training_manager.agent is None:
        return jsonify({'error': 'Agent not initialized'}), 400
    
    limit = request.args.get('limit', 50, type=int)
    entries = training_manager.agent.audit_log.chain[-limit:]
    
    # Verify integrity
    is_valid = training_manager.agent.audit_log.verify_integrity()
    
    return jsonify({
        'entries': entries,
        'total_entries': len(training_manager.agent.audit_log.chain),
        'integrity_verified': is_valid
    })

# ============================================================================
# WebSocket Events
# ============================================================================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info('Client connected')
    emit('connection_response', {
        'status': 'connected',
        'agent_status': training_manager.get_status()
    })

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info('Client disconnected')

@socketio.on('start_training')
def handle_start_training(data):
    """Start training session"""
    num_episodes = data.get('num_episodes', 100)
    max_steps = data.get('max_steps', 50)
    
    # Initialize agent if needed
    if training_manager.agent is None:
        config = data.get('config', {
            'state_dim': 10,
            'action_dim': 10,
            'latent_dim': 16,
            'skill_dim': 8,
            'batch_size': 64,
            'k_her': 4,
            'seed': 42
        })
        
        if not training_manager.initialize_agent(config):
            emit('training_error', {'error': 'Failed to initialize agent'})
            return
    
    if training_manager.start_training(num_episodes, max_steps):
        emit('training_started', {
            'num_episodes': num_episodes,
            'max_steps': max_steps,
            'config': asdict(training_manager.config)
        })
    else:
        emit('training_error', {'error': 'Failed to start training'})

@socketio.on('stop_training')
def handle_stop_training():
    """Stop training session"""
    if training_manager.stop_training():
        emit('training_stopped', {'message': 'Training stopped successfully'})
    else:
        emit('error', {'message': 'No active training to stop'})

@socketio.on('reset_agent')
def handle_reset():
    """Reset agent and clear history"""
    if training_manager.is_training:
        emit('error', {'message': 'Cannot reset during training'})
        return
    
    training_manager.agent = None
    training_manager.env = None
    training_manager.current_episode = 0
    training_manager.training_history = []
    
    emit('agent_reset', {'message': 'Agent reset successfully'})

@socketio.on('request_status')
def handle_status_request():
    """Send current status to client"""
    emit('status_update', training_manager.get_status())

# ============================================================================
# Main Entry Point
# ============================================================================

def run_server(host='0.0.0.0', port=5000, debug=False):
    """Run the Flask-SocketIO server"""
    logger.info(f"Starting VASE-Agent server on {host}:{port}")
    logger.info("WebSocket endpoint: ws://localhost:5000")
    logger.info("REST API endpoint: http://localhost:5000/api")
    
    socketio.run(app, host=host, port=port, debug=debug)

if __name__ == '__main__':
    # Initialize with default config on startup
    default_config = {
        'state_dim': 10,
        'action_dim': 10,
        'latent_dim': 16,
        'hidden_dim': 64,
        'skill_dim': 8,
        'gamma': 0.99,
        'tau': 0.005,
        'learning_rate_policy': 0.001,
        'learning_rate_critic': 0.001,
        'learning_rate_world_model': 0.0001,
        'learning_rate_intrinsic': 0.0001,
        'lambda_extrinsic': 1.0,
        'lambda_curiosity': 0.1,
        'lambda_novelty': 0.01,
        'lambda_skill': 0.1,
        'lambda_preference': 0.5,
        'exploration_noise': 0.2,
        'exploration_decay': 0.995,
        'min_exploration_noise': 0.01,
        'k_her': 4,
        'her_strategy': 'future',
        'buffer_size': 50000,
        'batch_size': 64,
        'min_buffer_size': 1000,
        'updates_per_step': 1,
        'seed': 42
    }
    
    training_manager.initialize_agent(default_config)
    
    run_server(host='0.0.0.0', port=5000, debug=True)
