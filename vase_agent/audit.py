class AuditLog:
    """Cryptographic audit trail"""
    def __init__(self):
        self.chain: List[Dict] = []
        self.last_hash = "0" * 64
    
    def log_transition(self, episode: int, step: int, state: np.ndarray, 
                      action: np.ndarray, reward: float, next_state: np.ndarray,
                      metadata: Optional[Dict] = None):
        """Log a transition with cryptographic hash"""
        entry = {
            'episode': episode,
            'step': step,
            'state': state.tolist(),
            'action': action.tolist(),
            'reward': float(reward),
            'next_state': next_state.tolist(),
            'metadata': metadata or {}
        }
        
        entry_json = json.dumps(entry, sort_keys=True)
        current_hash = hashlib.sha256(
            (entry_json + self.last_hash).encode()
        ).hexdigest()
        
        self.chain.append({
            'entry': entry,
            'hash': current_hash,
            'prev_hash': self.last_hash
        })
        
        self.last_hash = current_hash
    
    def verify_integrity(self) -> bool:
        """Verify chain integrity"""
        if not self.chain:
            return True
        
        prev_hash = "0" * 64
        for block in self.chain:
            if block['prev_hash'] != prev_hash:
                return False
            
            entry_json = json.dumps(block['entry'], sort_keys=True)
            expected_hash = hashlib.sha256(
                (entry_json + prev_hash).encode()
            ).hexdigest()
            
            if expected_hash != block['hash']:
                return False
            
            prev_hash = block['hash']
        
        return True
    
    def save(self, filepath: str):
        """Save audit log to file"""
        with open(filepath, 'w') as f:
            json.dump(self.chain, f, indent=2)
