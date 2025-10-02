
  useEffect(() => {
    if (isTraining && !USE_REAL_BACKEND) {
      animationRef.current = setInterval(simulateStep, 200);
    } else {
      if (animationRef.current) {
        clearInterval(animationRef.current);
      }
    }
    return () => {
      if (animationRef.current) {
        clearInterval(animationRef.current);
      }
    };
  }, [isTraining, episode, config]);

  const handleStartStop = () => {
    if (USE_REAL_BACKEND && socketRef.current) {
      if (isTraining) {
        // Stop training
        socketRef.current.emit('stop_training');
        setIsTraining(false);
      } else {
        // Start training
        socketRef.current.emit('start_training', {
          num_episodes: config.episodes,
          max_steps: config.stepsPerEpisode,
          config: {
            state_dim: config.state_dim,
            action_dim: config.action_dim,
            latent_dim: config.latent_dim,
            batch_size: config.batch_size,
            learning_rate_policy: config.learning_rate_policy,
            learning_rate_critic: config.learning_rate_critic,
            gamma: config.gamma,
            lambda_extrinsic: config.lambda_extrinsic,
            lambda_curiosity: config.lambda_curiosity,
            lambda_novelty: config.lambda_novelty,
            lambda_skill: config.lambda_skill,
            exploration_noise: config.exploration_noise,
            k_her: config.k_her
          }
        });
        setIsTraining(true);
      }
    } else {
      // Simulation mode
      setIsTraining(!isTraining);
    }
  };

  const handleReset = () => {
    if (USE_REAL_BACKEND && socketRef.current) {
      socketRef.current.emit('reset_agent');
    }
    setIsTraining(false);
    setEpisode(0);
    setTrainingData([]);
    setCurrentMetrics({
      reward: 0,
      steps: 0,
      bufferSize: 0,
      exploration: config.exploration_noise,
      safetyViolations: 0,
      successRate: 0
    });
    setAuditLog([]);
  };

  const handleSaveAgent = async () => {
    if (!USE_REAL_BACKEND) {
      alert('Save feature only available with real backend');
      return;
    }
    
    try {
      const response = await fetch(`${BACKEND_URL}/api/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filepath: 'vase_agent_checkpoint.pt' })
      });
      const data = await response.json();
      if (data.success) {
        alert('Agent saved successfully!');
      } else {
        alert('Failed to save agent: ' + data.error);
      }
    } catch (error) {
      alert('Error saving agent: ' + error.message);
    }
  };

  const handleLoadAgent = async () => {
    if (!USE_REAL_BACKEND) {
      alert('Load feature only available with real backend');
      return;
    }
    
    try {
      const response = await fetch(`${BACKEND_URL}/api/load`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filepath: 'vase_agent_checkpoint.pt' })
      });
      const data = await response.json();
      if (data.success) {
        alert('Agent loaded successfully!');
      } else {
        alert('Failed to load agent: ' + data.error);
      }
    } catch (error) {
      alert('Error loading agent: ' + error.message);
    }
  };import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, RotateCcw, Settings, Activity, Shield, Database, TrendingUp, Brain, Target, Zap, Wifi, WifiOff, Download, Upload } from 'lucide-react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, AreaChart, Area } from 'recharts';

// Configuration for backend connection
const BACKEND_URL = 'http://localhost:5000';
const USE_REAL_BACKEND = false; // Toggle this to switch between simulation and real backend

const VASEAgentDashboard = () => {
  const [isTraining, setIsTraining] = useState(false);
  const [episode, setEpisode] = useState(0);
  const [connected, setConnected] = useState(false);
  const [config, setConfig] = useState({
    episodes: 100,
    stepsPerEpisode: 50,
    state_dim: 10,
    action_dim: 10,
    latent_dim: 16,
    batch_size: 64,
    learning_rate_policy: 0.001,
    learning_rate_critic: 0.001,
    gamma: 0.99,
    lambda_extrinsic: 1.0,
    lambda_curiosity: 0.1,
    lambda_novelty: 0.01,
    lambda_skill: 0.1,
    exploration_noise: 0.2,
    k_her: 4
  });
  const socketRef = useRef(null);
  const [trainingData, setTrainingData] = useState([]);
  const [currentMetrics, setCurrentMetrics] = useState({
    reward: 0,
    steps: 0,
    bufferSize: 0,
    exploration: 0.2,
    safetyViolations: 0,
    successRate: 0
  });
  const [componentStatus, setComponentStatus] = useState({
    encoder: { active: false, loss: 0 },
    rssm: { active: false, loss: 0 },
    icm: { active: false, loss: 0 },
    rnd: { active: false, loss: 0 },
    diayn: { active: false, loss: 0 },
    policy: { active: false, loss: 0 },
    critic: { active: false, loss: 0 },
    shield: { active: false, interventions: 0 },
    auditLog: { active: false, entries: 0 }
  });
  const [rewardBreakdown, setRewardBreakdown] = useState([]);
  const [environmentState, setEnvironmentState] = useState({
    currentState: Array(10).fill(0),
    goalState: Array(10).fill(0),
    action: Array(10).fill(0),
    distance: 1.0
  });
  const [showConfig, setShowConfig] = useState(false);
  const [auditLog, setAuditLog] = useState([]);
  
  const animationRef = useRef(null);

  // Connect to WebSocket backend
  useEffect(() => {
    if (USE_REAL_BACKEND && typeof io !== 'undefined') {
      socketRef.current = io(BACKEND_URL);
      
      socketRef.current.on('connect', () => {
        console.log('Connected to VASE backend');
        setConnected(true);
      });
      
      socketRef.current.on('disconnect', () => {
        console.log('Disconnected from VASE backend');
        setConnected(false);
      });
      
      socketRef.current.on('connection_response', (data) => {
        console.log('Connection response:', data);
      });
      
      socketRef.current.on('training_update', (data) => {
        handleBackendUpdate(data);
      });
      
      socketRef.current.on('step_update', (data) => {
        handleStepUpdate(data);
      });
      
      socketRef.current.on('training_complete', (data) => {
        console.log('Training complete:', data);
        setIsTraining(false);
      });
      
      socketRef.current.on('training_error', (data) => {
        console.error('Training error:', data.error);
        alert('Training error: ' + data.error);
        setIsTraining(false);
      });
      
      return () => {
        if (socketRef.current) {
          socketRef.current.disconnect();
        }
      };
    }
  }, []);

  const handleBackendUpdate = (data) => {
    const stats = data.stats;
    setEpisode(data.episode);
    
    const newMetrics = {
      reward: stats.reward,
      steps: stats.steps,
      bufferSize: stats.buffer_size,
      exploration: stats.exploration_noise,
      safetyViolations: stats.safety_interventions,
      successRate: stats.success ? 1.0 : 0.0
    };
    
    setCurrentMetrics(newMetrics);
    
    // Update training data
    setTrainingData(prev => {
      const newData = [...prev, {
        episode: data.episode,
        reward: stats.reward,
        steps: stats.steps,
        bufferSize: stats.buffer_size,
        exploration: stats.exploration_noise,
        successRate: stats.success ? 100 : 0
      }];
      return newData.slice(-100);
    });
    
    // Update component status
    const losses = stats.component_losses || {};
    setComponentStatus({
      encoder: { active: true, loss: losses.encoder || 0 },
      rssm: { active: true, loss: losses.world_model || 0 },
      icm: { active: true, loss: losses.icm || 0 },
      rnd: { active: true, loss: losses.rnd || 0 },
      diayn: { active: true, loss: losses.diayn || 0 },
      policy: { active: true, loss: losses.policy || 0 },
      critic: { active: true, loss: losses.critic || 0 },
      shield: { active: true, interventions: stats.safety_interventions },
      auditLog: { active: true, entries: stats.audit_log_entries }
    });
    
    // Update reward breakdown
    const intrinsic = stats.intrinsic_rewards || {};
    setRewardBreakdown([
      { component: 'Extrinsic', value: stats.reward * config.lambda_extrinsic, fullMark: 10 },
      { component: 'Curiosity', value: (intrinsic.curiosity || 0) * 5, fullMark: 10 },
      { component: 'Novelty', value: (intrinsic.novelty || 0) * 10, fullMark: 10 },
      { component: 'Skill', value: (intrinsic.skill || 0) * 5, fullMark: 10 }
    ]);
  };

  const handleStepUpdate = (data) => {
    if (data.state && data.goal) {
      setEnvironmentState({
        currentState: data.state,
        goalState: data.goal,
        action: data.action || Array(10).fill(0),
        distance: data.distance
      });
    }
  };

  // Simulate training
  const simulateStep = () => {
    if (!isTraining) return;

    const ep = episode + 1;
    setEpisode(ep);

    // Generate realistic metrics
    const baseReward = -10 + (ep / config.episodes) * 15 + Math.random() * 5 - 2.5;
    const steps = Math.floor(30 + Math.random() * 20);
    const bufferSize = Math.min(50000, ep * 35);
    const exploration = Math.max(0.01, config.explorationNoise * Math.pow(0.995, ep));
    const safetyViolations = Math.floor(Math.random() * 3);
    const successRate = Math.min(1.0, Math.max(0, (ep / config.episodes) * 0.8 + Math.random() * 0.2));

    const newMetrics = {
      reward: baseReward,
      steps,
      bufferSize,
      exploration,
      safetyViolations,
      successRate
    };

    setCurrentMetrics(newMetrics);

    // Update training history
    setTrainingData(prev => {
      const newData = [...prev, {
        episode: ep,
        reward: baseReward,
        steps,
        bufferSize,
        exploration,
        successRate: successRate * 100
      }].slice(-100);
      return newData;
    });

    // Update component status with realistic losses
    setComponentStatus({
      encoder: { active: true, loss: 0.01 + Math.random() * 0.02 },
      rssm: { active: true, loss: 0.05 + Math.random() * 0.03 },
      icm: { active: true, loss: 0.08 + Math.random() * 0.04 },
      rnd: { active: true, loss: 0.03 + Math.random() * 0.02 },
      diayn: { active: true, loss: 0.15 + Math.random() * 0.05 },
      policy: { active: true, loss: 0.02 + Math.random() * 0.01 },
      critic: { active: true, loss: 0.12 + Math.random() * 0.06 },
      shield: { active: true, interventions: safetyViolations },
      auditLog: { active: true, entries: ep * steps }
    });

    // Update reward breakdown
    const extrinsic = baseReward * config.lambdaExtrinsic;
    const curiosity = (Math.random() * 2) * config.lambdaCuriosity;
    const novelty = (Math.random() * 5) * config.lambdaNovelty;
    const skill = (Math.random() * 1.5 - 0.5) * config.lambdaSkill;

    setRewardBreakdown([
      { component: 'Extrinsic', value: extrinsic, fullMark: 10 },
      { component: 'Curiosity', value: curiosity, fullMark: 10 },
      { component: 'Novelty', value: novelty, fullMark: 10 },
      { component: 'Skill', value: skill, fullMark: 10 }
    ]);

    // Update environment visualization
    const currentState = Array(10).fill(0).map(() => Math.random() * 2 - 1);
    const goalState = Array(10).fill(0).map(() => Math.random() * 2 - 1);
    const action = Array(10).fill(0).map(() => Math.random() * 2 - 1);
    const distance = Math.sqrt(currentState.reduce((sum, val, i) => sum + Math.pow(val - goalState[i], 2), 0));

    setEnvironmentState({ currentState, goalState, action, distance });

    // Add audit log entry
    setAuditLog(prev => {
      const newEntry = {
        episode: ep,
        step: steps,
        timestamp: new Date().toLocaleTimeString(),
        reward: baseReward.toFixed(2),
        hash: Math.random().toString(36).substring(2, 15),
        safe: safetyViolations === 0
      };
      return [newEntry, ...prev].slice(0, 50);
    });

    if (ep >= config.episodes) {
      setIsTraining(false);
      setEpisode(0);
    }
  };

  useEffect(() => {
    if (isTraining) {
      animationRef.current = setInterval(simulateStep, 200);
    } else {
      if (animationRef.current) {
        clearInterval(animationRef.current);
      }
    }
    return () => {
      if (animationRef.current) {
        clearInterval(animationRef.current);
      }
    };
  }, [isTraining, episode, config]);

  const handleStartStop = () => {
    setIsTraining(!isTraining);
  };

  const handleReset = () => {
    setIsTraining(false);
    setEpisode(0);
    setTrainingData([]);
    setCurrentMetrics({
      reward: 0,
      steps: 0,
      bufferSize: 0,
      exploration: config.explorationNoise,
      safetyViolations: 0,
      successRate: 0
    });
    setAuditLog([]);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 text-white p-6">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-3">
            <Brain className="w-10 h-10 text-purple-400" />
            <h1 className="text-4xl font-bold bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
              VASE-Agent
            </h1>
          </div>
          <button
            onClick={() => setShowConfig(!showConfig)}
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 transition-colors"
          >
            <Settings className="w-6 h-6" />
          </button>
        </div>
        <p className="text-slate-400 text-sm ml-13">
          Variational Audit Safety Exploration Agent - Real-time Training Dashboard
        </p>
      </div>

      {/* Config Panel */}
      {showConfig && (
        <div className="mb-6 p-6 bg-slate-800 rounded-xl border border-slate-700">
          <h3 className="text-xl font-semibold mb-4 flex items-center gap-2">
            <Settings className="w-5 h-5" />
            Configuration
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {Object.entries(config).map(([key, value]) => (
              <div key={key}>
                <label className="text-xs text-slate-400 mb-1 block capitalize">
                  {key.replace(/([A-Z])/g, ' $1').trim()}
                </label>
                <input
                  type="number"
                  step="0.001"
                  value={value}
                  onChange={(e) => setConfig(prev => ({ ...prev, [key]: parseFloat(e.target.value) }))}
                  disabled={isTraining}
                  className="w-full px-3 py-2 bg-slate-900 border border-slate-700 rounded text-sm disabled:opacity-50"
                />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Control Panel */}
      <div className="mb-6 flex gap-4">
        <button
          onClick={handleStartStop}
          className={`flex items-center gap-2 px-6 py-3 rounded-xl font-semibold transition-all ${
            isTraining
              ? 'bg-red-600 hover:bg-red-700'
              : 'bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700'
          }`}
        >
          {isTraining ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />}
          {isTraining ? 'Pause Training' : 'Start Training'}
        </button>
        <button
          onClick={handleReset}
          disabled={isTraining}
          className="flex items-center gap-2 px-6 py-3 rounded-xl font-semibold bg-slate-800 hover:bg-slate-700 disabled:opacity-50 transition-all"
        >
          <RotateCcw className="w-5 h-5" />
          Reset
        </button>
        <div className="flex-1 flex items-center justify-end gap-6">
          <div className="text-right">
            <div className="text-sm text-slate-400">Episode</div>
            <div className="text-2xl font-bold text-purple-400">{episode} / {config.episodes}</div>
          </div>
          <div className="text-right">
            <div className="text-sm text-slate-400">Progress</div>
            <div className="text-2xl font-bold text-pink-400">
              {((episode / config.episodes) * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      </div>

      {/* Main Metrics Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
        <MetricCard
          icon={<TrendingUp className="w-5 h-5" />}
          title="Episode Reward"
          value={currentMetrics.reward.toFixed(2)}
          color="purple"
        />
        <MetricCard
          icon={<Activity className="w-5 h-5" />}
          title="Steps"
          value={currentMetrics.steps}
          color="blue"
        />
        <MetricCard
          icon={<Database className="w-5 h-5" />}
          title="Buffer Size"
          value={currentMetrics.bufferSize.toLocaleString()}
          color="green"
        />
        <MetricCard
          icon={<Target className="w-5 h-5" />}
          title="Success Rate"
          value={`${(currentMetrics.successRate * 100).toFixed(1)}%`}
          color="pink"
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
        {/* Training Progress */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <TrendingUp className="w-5 h-5 text-purple-400" />
            Training Progress
          </h3>
          <ResponsiveContainer width="100%" height={250}>
            <AreaChart data={trainingData}>
              <defs>
                <linearGradient id="colorReward" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#a855f7" stopOpacity={0.8}/>
                  <stop offset="95%" stopColor="#a855f7" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="episode" stroke="#94a3b8" />
              <YAxis stroke="#94a3b8" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }}
                labelStyle={{ color: '#94a3b8' }}
              />
              <Area type="monotone" dataKey="reward" stroke="#a855f7" fillOpacity={1} fill="url(#colorReward)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Reward Breakdown */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Zap className="w-5 h-5 text-yellow-400" />
            Reward Components
          </h3>
          <ResponsiveContainer width="100%" height={250}>
            <RadarChart data={rewardBreakdown}>
              <PolarGrid stroke="#475569" />
              <PolarAngleAxis dataKey="component" stroke="#94a3b8" />
              <PolarRadiusAxis stroke="#94a3b8" />
              <Radar name="Reward" dataKey="value" stroke="#ec4899" fill="#ec4899" fillOpacity={0.6} />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Component Status Grid */}
      <div className="mb-6">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Activity className="w-5 h-5 text-green-400" />
          Component Status
        </h3>
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4">
          {Object.entries(componentStatus).map(([name, status]) => (
            <ComponentCard key={name} name={name} status={status} />
          ))}
        </div>
      </div>

      {/* Bottom Row: Exploration & Audit Log */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Exploration & Buffer */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700">
          <h3 className="text-lg font-semibold mb-4">Exploration & Buffer</h3>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={trainingData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="episode" stroke="#94a3b8" />
              <YAxis yAxisId="left" stroke="#94a3b8" />
              <YAxis yAxisId="right" orientation="right" stroke="#94a3b8" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #475569' }}
              />
              <Legend />
              <Line yAxisId="left" type="monotone" dataKey="exploration" stroke="#fbbf24" name="Exploration" strokeWidth={2} dot={false} />
              <Line yAxisId="right" type="monotone" dataKey="successRate" stroke="#10b981" name="Success Rate %" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Audit Log */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Shield className="w-5 h-5 text-blue-400" />
            Cryptographic Audit Log
          </h3>
          <div className="space-y-2 max-h-[200px] overflow-y-auto">
            {auditLog.length === 0 ? (
              <div className="text-slate-500 text-center py-8">No entries yet</div>
            ) : (
              auditLog.map((entry, idx) => (
                <div key={idx} className="flex items-center justify-between p-2 bg-slate-900 rounded text-xs">
                  <div className="flex items-center gap-2">
                    <div className={`w-2 h-2 rounded-full ${entry.safe ? 'bg-green-500' : 'bg-red-500'}`} />
                    <span className="text-slate-400">Ep {entry.episode}:{entry.step}</span>
                    <span className="text-slate-500">{entry.timestamp}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-purple-400">R: {entry.reward}</span>
                    <span className="text-slate-600 font-mono">{entry.hash.slice(0, 8)}...</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

const MetricCard = ({ icon, title, value, color }) => {
  const colorClasses = {
    purple: 'from-purple-600 to-purple-800',
    blue: 'from-blue-600 to-blue-800',
    green: 'from-green-600 to-green-800',
    pink: 'from-pink-600 to-pink-800'
  };

  return (
    <div className={`p-4 rounded-xl bg-gradient-to-br ${colorClasses[color]} border border-slate-700`}>
      <div className="flex items-center gap-2 mb-2 text-white/80">
        {icon}
        <span className="text-sm">{title}</span>
      </div>
      <div className="text-2xl font-bold">{value}</div>
    </div>
  );
};

const ComponentCard = ({ name, status }) => {
  const displayName = name.replace(/([A-Z])/g, ' $1').trim().toUpperCase();
  
  return (
    <div className="p-4 bg-slate-900 rounded-lg border border-slate-700">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-slate-400">{displayName}</span>
        <div className={`w-2 h-2 rounded-full ${status.active ? 'bg-green-500 animate-pulse' : 'bg-slate-600'}`} />
      </div>
      <div className="text-sm">
        {status.loss !== undefined ? (
          <span className="text-purple-400">Loss: {status.loss.toFixed(4)}</span>
        ) : status.interventions !== undefined ? (
          <span className="text-yellow-400">Int: {status.interventions}</span>
        ) : status.entries !== undefined ? (
          <span className="text-blue-400">{status.entries} entries</span>
        ) : null}
      </div>
    </div>
  );
};

export default VASEAgentDashboard;