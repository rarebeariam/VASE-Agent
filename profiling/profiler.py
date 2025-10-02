"""
VASE-Agent Performance Profiling and Optimization Tools

Features:
- Real-time performance monitoring
- Memory profiling
- GPU utilization tracking
- Component-wise timing analysis
- Bottleneck detection
- Optimization suggestions
- Performance reports

Installation:
pip install psutil py-cpuinfo nvidia-ml-py3 memory_profiler line_profiler
"""

import time
import psutil
import torch
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import json
import threading
from contextlib import contextmanager
import functools
import warnings

# Try to import GPU monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except:
    GPU_AVAILABLE = False
    warnings.warn("GPU monitoring not available. Install nvidia-ml-py3 for GPU metrics.")

# ============================================================================
# Performance Metrics Data Classes
# ============================================================================

@dataclass
class TimingMetrics:
    """Stores timing information for a component"""
    name: str
    total_time: float = 0.0
    call_count: int = 0
    min_time: float = float('inf')
    max_time: float = 0.0
    recent_times: deque = field(default_factory=lambda: deque(maxlen=100))
    
    @property
    def avg_time(self) -> float:
        return self.total_time / self.call_count if self.call_count > 0 else 0.0
    
    @property
    def recent_avg(self) -> float:
        return np.mean(self.recent_times) if self.recent_times else 0.0
    
    def update(self, elapsed: float):
        self.total_time += elapsed
        self.call_count += 1
        self.min_time = min(self.min_time, elapsed)
        self.max_time = max(self.max_time, elapsed)
        self.recent_times.append(elapsed)
    
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'total_time': self.total_time,
            'call_count': self.call_count,
            'avg_time': self.avg_time,
            'recent_avg': self.recent_avg,
            'min_time': self.min_time if self.min_time != float('inf') else 0.0,
            'max_time': self.max_time
        }

@dataclass
class MemoryMetrics:
    """Memory usage metrics"""
    timestamp: float
    cpu_percent: float
    memory_used_mb: float
    memory_percent: float
    gpu_memory_used_mb: float = 0.0
    gpu_memory_total_mb: float = 0.0
    gpu_utilization: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp,
            'cpu_percent': self.cpu_percent,
            'memory_used_mb': self.memory_used_mb,
            'memory_percent': self.memory_percent,
            'gpu_memory_used_mb': self.gpu_memory_used_mb,
            'gpu_memory_total_mb': self.gpu_memory_total_mb,
            'gpu_utilization': self.gpu_utilization
        }

@dataclass
class BottleneckReport:
    """Identifies performance bottlenecks"""
    component: str
    issue_type: str
    severity: str  # 'critical', 'warning', 'info'
    description: str
    suggestion: str
    metric_value: float
    
    def to_dict(self) -> Dict:
        return {
            'component': self.component,
            'issue_type': self.issue_type,
            'severity': self.severity,
            'description': self.description,
            'suggestion': self.suggestion,
            'metric_value': self.metric_value
        }

# ============================================================================
# Performance Profiler
# ============================================================================

class PerformanceProfiler:
    """
    Comprehensive performance profiler for VASE-Agent
    
    Tracks:
    - Execution time per component
    - Memory usage (CPU and GPU)
    - Throughput (steps/sec, episodes/sec)
    - Bottleneck detection
    - Optimization suggestions
    """
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.timings: Dict[str, TimingMetrics] = {}
        self.memory_history: deque = deque(maxlen=1000)
        self.throughput_history: deque = deque(maxlen=100)
        
        # System info
        self.process = psutil.Process()
        self.cpu_count = psutil.cpu_count()
        
        # GPU info
        self.gpu_handles = []
        if GPU_AVAILABLE:
            try:
                device_count = pynvml.nvmlDeviceGetCount()
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    self.gpu_handles.append(handle)
            except:
                pass
        
        # Performance tracking
        self.start_time = time.time()
        self.total_steps = 0
        self.total_episodes = 0
        
        # Background monitoring
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        
    def start_monitoring(self, interval: float = 1.0):
        """Start background resource monitoring"""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop background monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
    
    def _monitor_loop(self, interval: float):
        """Background monitoring loop"""
        while self.monitoring:
            metrics = self.capture_memory_snapshot()
            self.memory_history.append(metrics)
            time.sleep(interval)
    
    @contextmanager
    def profile(self, component_name: str):
        """Context manager for profiling a code block"""
        if not self.enabled:
            yield
            return
        
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.record_timing(component_name, elapsed)
    
    def record_timing(self, component_name: str, elapsed: float):
        """Record timing for a component"""
        if component_name not in self.timings:
            self.timings[component_name] = TimingMetrics(name=component_name)
        self.timings[component_name].update(elapsed)
    
    def capture_memory_snapshot(self) -> MemoryMetrics:
        """Capture current memory usage"""
        # CPU metrics
        cpu_percent = self.process.cpu_percent()
        memory_info = self.process.memory_info()
        memory_used_mb = memory_info.rss / 1024 / 1024
        memory_percent = self.process.memory_percent()
        
        # GPU metrics
        gpu_memory_used = 0.0
        gpu_memory_total = 0.0
        gpu_util = 0.0
        
        if self.gpu_handles:
            try:
                # Average across all GPUs
                for handle in self.gpu_handles:
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util_info = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_memory_used += mem_info.used / 1024 / 1024
                    gpu_memory_total += mem_info.total / 1024 / 1024
                    gpu_util += util_info.gpu
                
                gpu_memory_used /= len(self.gpu_handles)
                gpu_memory_total /= len(self.gpu_handles)
                gpu_util /= len(self.gpu_handles)
            except:
                pass
        
        return MemoryMetrics(
            timestamp=time.time() - self.start_time,
            cpu_percent=cpu_percent,
            memory_used_mb=memory_used_mb,
            memory_percent=memory_percent,
            gpu_memory_used_mb=gpu_memory_used,
            gpu_memory_total_mb=gpu_memory_total,
            gpu_utilization=gpu_util
        )
    
    def record_throughput(self, steps: int, episodes: int, duration: float):
        """Record throughput metrics"""
        self.total_steps += steps
        self.total_episodes += episodes
        
        self.throughput_history.append({
            'timestamp': time.time() - self.start_time,
            'steps_per_sec': steps / duration if duration > 0 else 0,
            'episodes_per_sec': episodes / duration if duration > 0 else 0
        })
    
    def detect_bottlenecks(self, threshold_percentile: float = 90) -> List[BottleneckReport]:
        """Detect performance bottlenecks"""
        bottlenecks = []
        
        # 1. Check slow components
        if self.timings:
            all_times = [t.avg_time for t in self.timings.values()]
            if all_times:
                threshold = np.percentile(all_times, threshold_percentile)
                
                for name, metrics in self.timings.items():
                    if metrics.avg_time > threshold:
                        bottlenecks.append(BottleneckReport(
                            component=name,
                            issue_type='slow_execution',
                            severity='warning' if metrics.avg_time < 2 * threshold else 'critical',
                            description=f'{name} is slow (avg: {metrics.avg_time*1000:.2f}ms)',
                            suggestion=f'Consider optimizing {name} or moving to GPU if possible',
                            metric_value=metrics.avg_time
                        ))
        
        # 2. Check memory usage
        if self.memory_history:
            recent_memory = list(self.memory_history)[-10:]
            avg_memory_percent = np.mean([m.memory_percent for m in recent_memory])
            
            if avg_memory_percent > 80:
                bottlenecks.append(BottleneckReport(
                    component='system_memory',
                    issue_type='high_memory',
                    severity='critical',
                    description=f'High memory usage: {avg_memory_percent:.1f}%',
                    suggestion='Reduce buffer size, batch size, or enable gradient checkpointing',
                    metric_value=avg_memory_percent
                ))
            elif avg_memory_percent > 60:
                bottlenecks.append(BottleneckReport(
                    component='system_memory',
                    issue_type='moderate_memory',
                    severity='warning',
                    description=f'Moderate memory usage: {avg_memory_percent:.1f}%',
                    suggestion='Monitor memory usage and consider optimization',
                    metric_value=avg_memory_percent
                ))
        
        # 3. Check GPU utilization (if available)
        if self.gpu_handles and self.memory_history:
            recent_memory = list(self.memory_history)[-10:]
            avg_gpu_util = np.mean([m.gpu_utilization for m in recent_memory])
            
            if avg_gpu_util < 30 and avg_gpu_util > 0:
                bottlenecks.append(BottleneckReport(
                    component='gpu_utilization',
                    issue_type='low_gpu_usage',
                    severity='info',
                    description=f'Low GPU utilization: {avg_gpu_util:.1f}%',
                    suggestion='Increase batch size or move more operations to GPU',
                    metric_value=avg_gpu_util
                ))
        
        # 4. Check for variance in execution time (instability)
        for name, metrics in self.timings.items():
            if len(metrics.recent_times) > 10:
                std = np.std(metrics.recent_times)
                mean = np.mean(metrics.recent_times)
                cv = std / mean if mean > 0 else 0  # Coefficient of variation
                
                if cv > 0.5:  # High variance
                    bottlenecks.append(BottleneckReport(
                        component=name,
                        issue_type='unstable_timing',
                        severity='info',
                        description=f'{name} has unstable execution time (CV: {cv:.2f})',
                        suggestion='Check for conditional branches or variable-size operations',
                        metric_value=cv
                    ))
        
        return bottlenecks
    
    def get_summary(self) -> Dict:
        """Get comprehensive performance summary"""
        total_runtime = time.time() - self.start_time
        
        # Component timings
        timing_summary = {}
        total_profiled_time = 0.0
        
        for name, metrics in sorted(self.timings.items(), 
                                   key=lambda x: x[1].total_time, 
                                   reverse=True):
            timing_summary[name] = metrics.to_dict()
            total_profiled_time += metrics.total_time
        
        # Calculate overhead
        overhead_percent = 0.0
        if total_runtime > 0:
            # Estimate profiling overhead
            profiling_overhead = len(self.timings) * 1e-6  # ~1μs per timing call
            overhead_percent = (profiling_overhead / total_runtime) * 100
        
        # Memory summary
        memory_summary = {}
        if self.memory_history:
            recent_memory = list(self.memory_history)[-10:]
            memory_summary = {
                'current_cpu_percent': recent_memory[-1].cpu_percent,
                'current_memory_mb': recent_memory[-1].memory_used_mb,
                'current_memory_percent': recent_memory[-1].memory_percent,
                'peak_memory_mb': max(m.memory_used_mb for m in self.memory_history),
                'avg_memory_mb': np.mean([m.memory_used_mb for m in self.memory_history])
            }
            
            if self.gpu_handles:
                memory_summary.update({
                    'current_gpu_memory_mb': recent_memory[-1].gpu_memory_used_mb,
                    'current_gpu_utilization': recent_memory[-1].gpu_utilization,
                    'peak_gpu_memory_mb': max(m.gpu_memory_used_mb for m in self.memory_history),
                    'avg_gpu_utilization': np.mean([m.gpu_utilization for m in self.memory_history])
                })
        
        # Throughput summary
        throughput_summary = {}
        if self.throughput_history:
            recent_throughput = list(self.throughput_history)[-10:]
            throughput_summary = {
                'avg_steps_per_sec': np.mean([t['steps_per_sec'] for t in recent_throughput]),
                'avg_episodes_per_sec': np.mean([t['episodes_per_sec'] for t in recent_throughput]),
                'total_steps': self.total_steps,
                'total_episodes': self.total_episodes
            }
        
        # Bottlenecks
        bottlenecks = self.detect_bottlenecks()
        
        return {
            'runtime_seconds': total_runtime,
            'profiling_overhead_percent': overhead_percent,
            'component_timings': timing_summary,
            'memory_metrics': memory_summary,
            'throughput_metrics': throughput_summary,
            'bottlenecks': [b.to_dict() for b in bottlenecks],
            'system_info': {
                'cpu_count': self.cpu_count,
                'gpu_count': len(self.gpu_handles),
                'torch_cuda_available': torch.cuda.is_available()
            }
        }
    
    def generate_report(self, filepath: str = 'performance_report.json'):
        """Generate detailed performance report"""
        summary = self.get_summary()
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Performance report saved to {filepath}")
        return summary
    
    def print_summary(self):
        """Print human-readable summary"""
        summary = self.get_summary()
        
        print("\n" + "="*70)
        print("VASE-Agent Performance Summary")
        print("="*70)
        
        print(f"\n⏱️  Runtime: {summary['runtime_seconds']:.2f}s")
        print(f"⚙️  Profiling Overhead: {summary['profiling_overhead_percent']:.4f}%")
        
        # Component timings
        if summary['component_timings']:
            print("\n📊 Component Timings (Top 10):")
            print(f"{'Component':<25} {'Calls':<10} {'Avg (ms)':<12} {'Total (s)':<12} {'%'}")
            print("-" * 70)
            
            total_time = sum(t['total_time'] for t in summary['component_timings'].values())
            
            for i, (name, metrics) in enumerate(list(summary['component_timings'].items())[:10]):
                percent = (metrics['total_time'] / total_time * 100) if total_time > 0 else 0
                print(f"{name:<25} {metrics['call_count']:<10} "
                      f"{metrics['avg_time']*1000:<12.3f} "
                      f"{metrics['total_time']:<12.3f} {percent:>5.1f}%")
        
        # Memory metrics
        if summary['memory_metrics']:
            print("\n💾 Memory Usage:")
            mem = summary['memory_metrics']
            print(f"  CPU Memory: {mem.get('current_memory_mb', 0):.1f} MB "
                  f"({mem.get('current_memory_percent', 0):.1f}%)")
            print(f"  Peak Memory: {mem.get('peak_memory_mb', 0):.1f} MB")
            
            if 'current_gpu_memory_mb' in mem:
                print(f"  GPU Memory: {mem['current_gpu_memory_mb']:.1f} MB")
                print(f"  GPU Utilization: {mem['current_gpu_utilization']:.1f}%")
        
        # Throughput
        if summary['throughput_metrics']:
            print("\n🚀 Throughput:")
            tp = summary['throughput_metrics']
            print(f"  Steps/sec: {tp.get('avg_steps_per_sec', 0):.2f}")
            print(f"  Episodes/sec: {tp.get('avg_episodes_per_sec', 0):.4f}")
            print(f"  Total Steps: {tp.get('total_steps', 0)}")
            print(f"  Total Episodes: {tp.get('total_episodes', 0)}")
        
        # Bottlenecks
        if summary['bottlenecks']:
            print("\n⚠️  Detected Bottlenecks:")
            for bottleneck in summary['bottlenecks']:
                severity_icon = {
                    'critical': '🔴',
                    'warning': '🟡',
                    'info': '🔵'
                }.get(bottleneck['severity'], '⚪')
                
                print(f"\n{severity_icon} {bottleneck['component']} - {bottleneck['issue_type']}")
                print(f"  └─ {bottleneck['description']}")
                print(f"  💡 {bottleneck['suggestion']}")
        else:
            print("\n✅ No significant bottlenecks detected!")
        
        print("\n" + "="*70 + "\n")

# ============================================================================
# Decorators for Easy Profiling
# ============================================================================

def profile_function(profiler: PerformanceProfiler, component_name: Optional[str] = None):
    """Decorator to profile a function"""
    def decorator(func: Callable):
        name = component_name or func.__name__
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with profiler.profile(name):
                return func(*args, **kwargs)
        return wrapper
    return decorator

# ============================================================================
# Integration with VASE Agent
# ============================================================================

class ProfiledVASEAgent:
    """
    Wrapper for VASEAgent with built-in profiling
    
    Usage:
        profiler = PerformanceProfiler()
        agent = ProfiledVASEAgent(base_agent, profiler)
        agent.train(episodes=100)
        profiler.print_summary()
    """
    
    def __init__(self, base_agent, profiler: PerformanceProfiler):
        self.agent = base_agent
        self.profiler = profiler
        self.profiler.start_monitoring(interval=1.0)
    
    def train_episode(self, episode_num: int, max_steps: int):
        """Profile training episode"""
        episode_start = time.time()
        
        with self.profiler.profile('train_episode'):
            # Reset
            with self.profiler.profile('env_reset'):
                state, goal = self.agent.env.reset()
            
            with self.profiler.profile('sample_skill'):
                skill = self.agent.diayn.sample_skill()[0]
            
            self.agent.buffer.start_episode(skill)
            
            episode_reward = 0.0
            episode_steps = 0
            
            for step in range(max_steps):
                # Action selection
                with self.profiler.profile('select_action'):
                    action = self.agent.select_action(state, goal, skill, training=True)
                
                # Safety shield
                with self.profiler.profile('safety_shield'):
                    safe_action = self.agent.shield.filter_action(state, action)
                
                # Environment step
                with self.profiler.profile('env_step'):
                    next_state, reward_ext, done, info = self.agent.env.step(safe_action)
                
                achieved_goal = info.get('achieved_goal', next_state.copy())
                
                # Store transition
                with self.profiler.profile('store_transition'):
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
                
                # Audit log
                with self.profiler.profile('audit_log'):
                    self.agent.audit_log.log_transition(
                        episode=episode_num, step=step, state=state,
                        action=safe_action, reward=reward_ext, next_state=next_state,
                        metadata={'skill': int(skill), 'goal': goal.tolist()}
                    )
                
                episode_reward += reward_ext
                episode_steps += 1
                
                # Network updates
                if len(self.agent.buffer) >= self.agent.config.min_buffer_size:
                    for _ in range(self.agent.config.updates_per_step):
                        with self.profiler.profile('sample_batch'):
                            batch = self.agent.buffer.sample_batch(self.agent.config.batch_size)
                        
                        if batch is not None:
                            with self.profiler.profile('update_networks'):
                                self.agent.update_networks(batch)
                
                state = next_state
                
                if done:
                    break
            
            self.agent.buffer.end_episode()
            
            # Decay exploration
            self.agent.exploration_noise = max(
                self.agent.config.min_exploration_noise,
                self.agent.exploration_noise * self.agent.config.exploration_decay
            )
        
        # Record throughput
        episode_duration = time.time() - episode_start
        self.profiler.record_throughput(episode_steps, 1, episode_duration)
        
        return {
            'episode': episode_num + 1,
            'reward': float(episode_reward),
            'steps': episode_steps,
            'duration': episode_duration
        }
    
    def train(self, num_episodes: int, max_steps_per_episode: int = 100):
        """Profile full training run"""
        print(f"Starting profiled training for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            stats = self.train_episode(episode, max_steps_per_episode)
            
            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{num_episodes} | "
                      f"Reward: {stats['reward']:.2f} | "
                      f"Steps: {stats['steps']} | "
                      f"Time: {stats['duration']:.2f}s")
        
        # Stop monitoring and generate report
        self.profiler.stop_monitoring()
        self.profiler.print_summary()
        self.profiler.generate_report()

# ============================================================================
# Main Demo
# ============================================================================

if __name__ == "__main__":
    print("VASE-Agent Performance Profiler Demo")
    print("="*70)
    
    # Create profiler
    profiler = PerformanceProfiler(enabled=True)
    
    # Example: Profile some operations
    with profiler.profile('example_operation'):
        time.sleep(0.01)
        x = torch.randn(1000, 1000)
        y = torch.matmul(x, x.T)
    
    with profiler.profile('another_operation'):
        time.sleep(0.005)
        z = y.mean()
    
    # Simulate some episodes
    for i in range(5):
        with profiler.profile('train_episode'):
            time.sleep(0.1)
            profiler.record_throughput(50, 1, 0.1)
    
    # Generate report
    profiler.print_summary()
    profiler.generate_report('demo_performance_report.json')
    
    print("\n✅ Demo complete! Check 'demo_performance_report.json' for detailed metrics.")
