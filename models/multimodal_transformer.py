# Enhanced ML Models for Farmer Community Knowledge Exchange

import numpy as np
from typing import Dict, List, Tuple, Any
import json
from collections import defaultdict

# ===============================================
# 1. Multimodal Transformer for Knowledge Fusion
# ===============================================

class MultimodalTransformer:
    """
    Fuses multiple data modalities: text, images, satellite NDVI, weather, and pest alerts
    into a unified embedding space for knowledge representation.
    """
    
    def __init__(self, embed_dim: int = 256):
        self.embed_dim = embed_dim
        self.text_vocab = {}
        self.vocab_count = 0
        
    def _text_embedding(self, text: str) -> np.ndarray:
        """Convert text to embedding using simple bag-of-words + TF-IDF approximation"""
        words = text.lower().split()
        embed = np.zeros(self.embed_dim)
        
        for i, word in enumerate(words[:self.embed_dim//2]):
            if word not in self.text_vocab:
                self.text_vocab[word] = self.vocab_count % self.embed_dim
                self.vocab_count += 1
            idx = self.text_vocab[word]
            embed[idx] += 1.0 / (i + 1)  # Position weighting
            
        return embed / (np.linalg.norm(embed) + 1e-8)
    
    def _image_embedding(self, image_path: str = None) -> np.ndarray:
        """Simulate image feature extraction (would use CNN in production)"""
        if not image_path:
            return np.zeros(self.embed_dim)
        
        # Simulate pre-trained CNN features
        np.random.seed(hash(image_path) % 2**32)
        features = np.random.randn(self.embed_dim) * 0.5
        return features / (np.linalg.norm(features) + 1e-8)
    
    def _satellite_embedding(self, ndvi_value: float, location: Tuple[float, float]) -> np.ndarray:
        """Embed satellite NDVI data with spatial context"""
        embed = np.zeros(self.embed_dim)
        
        # NDVI features
        embed[0] = ndvi_value
        embed[1] = ndvi_value ** 2
        embed[2] = np.log(ndvi_value + 1)
        
        # Spatial features
        lat, lon = location
        embed[3] = np.sin(lat * np.pi / 180)
        embed[4] = np.cos(lat * np.pi / 180)
        embed[5] = np.sin(lon * np.pi / 180)
        embed[6] = np.cos(lon * np.pi / 180)
        
        return embed
    
    def _weather_embedding(self, weather_data: Dict) -> np.ndarray:
        """Embed weather conditions"""
        embed = np.zeros(self.embed_dim)
        
        embed[0] = weather_data.get('temperature', 25) / 50.0
        embed[1] = weather_data.get('humidity', 60) / 100.0
        embed[2] = weather_data.get('rainfall', 0) / 100.0
        embed[3] = weather_data.get('wind_speed', 5) / 30.0
        
        return embed
    
    def _pest_alert_embedding(self, alerts: List[str]) -> np.ndarray:
        """Embed pest/disease alerts"""
        embed = np.zeros(self.embed_dim)
        
        pest_types = {
            'blast': 0, 'blight': 1, 'rust': 2, 'aphid': 3,
            'locust': 4, 'bollworm': 5, 'stemrot': 6
        }
        
        for alert in alerts:
            alert_lower = alert.lower()
            for pest, idx in pest_types.items():
                if pest in alert_lower:
                    embed[idx] = 1.0
                    
        return embed
    
    def fuse_observation(self, observation: Dict) -> np.ndarray:
        """
        Main fusion function: combine all modalities into unified representation
        """
        # Extract embeddings from each modality
        text_emb = self._text_embedding(observation.get('text', ''))
        image_emb = self._image_embedding(observation.get('image'))
        
        location = (observation.get('lat', 0), observation.get('lon', 0))
        satellite_emb = self._satellite_embedding(
            observation.get('ndvi', 0.5), 
            location
        )
        
        weather_emb = self._weather_embedding(observation.get('weather', {}))
        pest_emb = self._pest_alert_embedding(observation.get('alerts', []))
        
        # Weighted fusion with attention mechanism
        weights = self._compute_attention_weights(observation)
        
        fused = (
            weights['text'] * text_emb +
            weights['image'] * image_emb +
            weights['satellite'] * satellite_emb +
            weights['weather'] * weather_emb +
            weights['pest'] * pest_emb
        )
        
        return fused / (np.linalg.norm(fused) + 1e-8)
    
    def _compute_attention_weights(self, observation: Dict) -> Dict[str, float]:
        """Compute attention weights for each modality"""
        weights = {
            'text': 0.3 if observation.get('text') else 0.0,
            'image': 0.2 if observation.get('image') else 0.0,
            'satellite': 0.2,
            'weather': 0.15,
            'pest': 0.15
        }
        
        # Normalize
        total = sum(weights.values()) or 1.0
        return {k: v/total for k, v in weights.items()}
    
    def compute_similarity(self, obs1: Dict, obs2: Dict) -> float:
        """Compute cosine similarity between two observations"""
        emb1 = self.fuse_observation(obs1)
        emb2 = self.fuse_observation(obs2)
        
        return np.dot(emb1, emb2)


# ===============================================
# 2. Graph Neural Network for Knowledge Flow
# ===============================================

class KnowledgeGNN:
    """
    Models the flow of agricultural knowledge through the farmer community network.
    Uses message passing to propagate insights across connected farmers.
    """
    
    def __init__(self, embed_dim: int = 256, num_layers: int = 3):
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.node_embeddings = {}
        self.edges = defaultdict(list)
        
    def add_node(self, node_id: str, features: np.ndarray):
        """Add a farmer/location node to the graph"""
        self.node_embeddings[node_id] = features
        
    def add_edge(self, from_node: str, to_node: str, weight: float = 1.0):
        """Add connection between farmers (geographical proximity, interaction, etc.)"""
        self.edges[from_node].append((to_node, weight))
        
    def build_spatial_graph(self, observations: List[Dict], proximity_threshold: float = 0.1):
        """
        Build graph based on geographical proximity of observations
        proximity_threshold in degrees (approx 11km)
        """
        self.edges.clear()
        
        for i, obs1 in enumerate(observations):
            node1 = f"obs_{obs1.get('id', i)}"
            
            for j, obs2 in enumerate(observations):
                if i == j:
                    continue
                    
                node2 = f"obs_{obs2.get('id', j)}"
                
                # Calculate distance
                lat1, lon1 = obs1.get('lat', 0), obs1.get('lon', 0)
                lat2, lon2 = obs2.get('lat', 0), obs2.get('lon', 0)
                
                distance = np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
                
                if distance < proximity_threshold:
                    weight = 1.0 / (distance + 0.01)  # Inverse distance weighting
                    self.add_edge(node1, node2, weight)
    
    def propagate(self, num_steps: int = None) -> Dict[str, np.ndarray]:
        """
        Message passing: propagate knowledge through the graph network
        Each node aggregates information from its neighbors
        """
        if num_steps is None:
            num_steps = self.num_layers
            
        current_embeddings = self.node_embeddings.copy()
        
        for step in range(num_steps):
            new_embeddings = {}
            
            for node_id, node_features in current_embeddings.items():
                # Aggregate messages from neighbors
                messages = [node_features]  # Self message
                weights_list = [1.0]
                
                for neighbor_id, edge_weight in self.edges.get(node_id, []):
                    if neighbor_id in current_embeddings:
                        messages.append(current_embeddings[neighbor_id])
                        weights_list.append(edge_weight)
                
                # Weighted aggregation
                if messages:
                    weights_array = np.array(weights_list)
                    weights_array = weights_array / weights_array.sum()
                    
                    aggregated = sum(w * m for w, m in zip(weights_array, messages))
                    
                    # Non-linear transformation (ReLU activation)
                    new_embeddings[node_id] = np.maximum(0, aggregated)
                else:
                    new_embeddings[node_id] = node_features
                    
            current_embeddings = new_embeddings
            
        return current_embeddings
    
    def detect_knowledge_clusters(self, embeddings: Dict[str, np.ndarray], num_clusters: int = 5) -> Dict:
        """
        Identify clusters of similar farming knowledge/practices
        """
        if not embeddings:
            return {}
            
        # Simple k-means clustering
        nodes = list(embeddings.keys())
        vectors = np.array([embeddings[n] for n in nodes])
        
        # Initialize centroids randomly
        np.random.seed(42)
        indices = np.random.choice(len(vectors), min(num_clusters, len(vectors)), replace=False)
        centroids = vectors[indices]
        
        # Iterative assignment
        for _ in range(10):
            # Assign to nearest centroid
            distances = np.array([[np.linalg.norm(v - c) for c in centroids] for v in vectors])
            assignments = np.argmin(distances, axis=1)
            
            # Update centroids
            for k in range(num_clusters):
                cluster_points = vectors[assignments == k]
                if len(cluster_points) > 0:
                    centroids[k] = cluster_points.mean(axis=0)
        
        # Create cluster mapping
        clusters = defaultdict(list)
        for node, assignment in zip(nodes, assignments):
            clusters[f"cluster_{assignment}"].append(node)
            
        return dict(clusters)


# ===============================================
# 3. Reinforcement Learning for Info Dissemination
# ===============================================

class ConnectXAgent:
    """
    RL agent to optimize information dissemination strategy.
    Learns when and how to broadcast alerts, share knowledge, and route information.
    """
    
    def __init__(self, action_space: List[str] = None):
        self.action_space = action_space or [
            'broadcast_all',
            'targeted_nearby',
            'high_priority_only',
            'cluster_leaders',
            'wait'
        ]
        
        # Q-table for state-action values
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Hyperparameters
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 0.1  # Exploration rate
        
        self.action_history = []
        
    def _get_state_key(self, state: Dict) -> str:
        """Convert state to hashable key"""
        severity = state.get('severity', 'medium')
        urgency = state.get('urgency', 'medium')
        affected_area = 'large' if state.get('affected_count', 0) > 10 else 'small'
        
        return f"{severity}_{urgency}_{affected_area}"
    
    def decide(self, state: Dict) -> Dict[str, Any]:
        """
        Decide optimal dissemination action based on current state
        
        State includes:
        - severity: critical/high/medium/low
        - urgency: immediate/soon/normal
        - affected_count: number of affected farmers
        - message_type: pest_alert/weather/tip/success_story
        """
        state_key = self._get_state_key(state)
        
        # Epsilon-greedy exploration
        if np.random.random() < self.epsilon:
            action = np.random.choice(self.action_space)
        else:
            # Choose action with highest Q-value
            q_values = self.q_table[state_key]
            if q_values:
                action = max(q_values.items(), key=lambda x: x[1])[0]
            else:
                action = 'broadcast_all'  # Default
        
        self.action_history.append((state_key, action))
        
        return {
            'action': action,
            'confidence': self._get_confidence(state_key, action),
            'reasoning': self._get_reasoning(state, action)
        }
    
    def update(self, state: Dict, action: str, reward: float, next_state: Dict):
        """
        Update Q-values based on observed reward
        
        Rewards:
        - High positive: critical info reached affected farmers quickly
        - Moderate positive: useful info shared efficiently
        - Negative: information overload, missed critical alerts
        """
        state_key = self._get_state_key(state)
        next_state_key = self._get_state_key(next_state)
        
        # Q-learning update
        old_value = self.q_table[state_key][action]
        
        next_max = max(self.q_table[next_state_key].values()) if self.q_table[next_state_key] else 0
        
        new_value = old_value + self.learning_rate * (
            reward + self.discount_factor * next_max - old_value
        )
        
        self.q_table[state_key][action] = new_value
    
    def _get_confidence(self, state_key: str, action: str) -> float:
        """Get confidence score for the chosen action"""
        q_values = self.q_table[state_key]
        if not q_values:
            return 0.5
        
        action_value = q_values.get(action, 0)
        max_value = max(q_values.values())
        
        if max_value == 0:
            return 0.5
            
        return (action_value / max_value) * 0.8 + 0.2  # Scale to 0.2-1.0
    
    def _get_reasoning(self, state: Dict, action: str) -> str:
        """Generate explanation for the action"""
        severity = state.get('severity', 'medium')
        urgency = state.get('urgency', 'medium')
        
        reasons = {
            'broadcast_all': f"High {severity} severity and {urgency} urgency require wide dissemination",
            'targeted_nearby': "Localized issue - notifying nearby farmers efficiently",
            'high_priority_only': "Filtering for critical alerts to avoid information overload",
            'cluster_leaders': "Using influential farmers to cascade information",
            'wait': "Non-urgent - allowing information to propagate organically"
        }
        
        return reasons.get(action, "Optimizing information flow")
    
    def get_dissemination_strategy(self, observations: List[Dict]) -> List[Dict]:
        """
        Generate complete dissemination strategy for a batch of observations
        """
        strategies = []
        
        for obs in observations:
            # Analyze observation to determine state
            state = self._analyze_observation(obs)
            
            # Get optimal action
            decision = self.decide(state)
            
            strategies.append({
                'observation_id': obs.get('id'),
                'action': decision['action'],
                'confidence': decision['confidence'],
                'reasoning': decision['reasoning'],
                'target_farmers': self._get_target_farmers(obs, decision['action'])
            })
            
        return strategies
    
    def _analyze_observation(self, obs: Dict) -> Dict:
        """Analyze observation to create state representation"""
        tags = obs.get('tags', [])
        text = obs.get('text', '').lower()
        
        # Determine severity
        severity = 'low'
        if any(word in text for word in ['critical', 'emergency', 'urgent', 'severe']):
            severity = 'critical'
        elif any(tag in ['pest', 'disease', 'drought'] for tag in tags):
            severity = 'high'
        elif any(tag in ['warning', 'alert'] for tag in tags):
            severity = 'medium'
        
        # Determine urgency
        urgency = 'normal'
        if 'immediate' in text or 'now' in text:
            urgency = 'immediate'
        elif 'soon' in text or 'quickly' in text:
            urgency = 'soon'
        
        return {
            'severity': severity,
            'urgency': urgency,
            'affected_count': 1,  # Would calculate from graph
            'message_type': tags[0] if tags else 'general'
        }
    
    def _get_target_farmers(self, obs: Dict, action: str) -> List[str]:
        """Determine which farmers should receive this information"""
        if action == 'broadcast_all':
            return ['all']
        elif action == 'targeted_nearby':
            return ['nearby']
        elif action == 'high_priority_only':
            return ['subscribed']
        elif action == 'cluster_leaders':
            return ['leaders']
        else:
            return []


# ===============================================
# 4. Integrated Knowledge Exchange System
# ===============================================

class FarmerKnowledgeSystem:
    """
    Integrates all ML components for end-to-end knowledge exchange
    """
    
    def __init__(self):
        self.transformer = MultimodalTransformer()
        self.gnn = KnowledgeGNN()
        self.rl_agent = ConnectXAgent()
        
    def process_observation(self, observation: Dict) -> Dict:
        """Process a new farmer observation through the full pipeline"""
        # 1. Multimodal embedding
        embedding = self.transformer.fuse_observation(observation)
        
        # 2. Add to knowledge graph
        node_id = f"obs_{observation.get('id')}"
        self.gnn.add_node(node_id, embedding)
        
        # 3. Determine dissemination strategy
        state = self.rl_agent._analyze_observation(observation)
        decision = self.rl_agent.decide(state)
        
        return {
            'embedding': embedding.tolist()[:10],  # First 10 dims for display
            'node_id': node_id,
            'dissemination': decision,
            'processed': True
        }
    
    def find_similar_observations(self, query_obs: Dict, observations: List[Dict], top_k: int = 5) -> List[Dict]:
        """Find most similar observations using multimodal embeddings"""
        query_emb = self.transformer.fuse_observation(query_obs)
        
        similarities = []
        for obs in observations:
            obs_emb = self.transformer.fuse_observation(obs)
            similarity = np.dot(query_emb, obs_emb)
            similarities.append((obs, similarity))
        
        # Sort and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return [
            {**obs, 'similarity_score': float(score)}
            for obs, score in similarities[:top_k]
        ]
    
    def propagate_knowledge(self, observations: List[Dict]) -> Dict:
        """Run full knowledge propagation pipeline"""
        # Build graph from observations
        self.gnn.build_spatial_graph(observations)
        
        # Add embeddings to graph
        for obs in observations:
            node_id = f"obs_{obs.get('id')}"
            embedding = self.transformer.fuse_observation(obs)
            self.gnn.add_node(node_id, embedding)
        
        # Propagate through network
        propagated = self.gnn.propagate()
        
        # Detect knowledge clusters
        clusters = self.gnn.detect_knowledge_clusters(propagated)
        
        # Generate dissemination strategies
        strategies = self.rl_agent.get_dissemination_strategy(observations)
        
        return {
            'propagated_embeddings': len(propagated),
            'knowledge_clusters': len(clusters),
            'clusters': {k: len(v) for k, v in clusters.items()},
            'dissemination_strategies': strategies
        }


# Example usage
if __name__ == "__main__":
    system = FarmerKnowledgeSystem()
    
    # Example observation
    obs = {
        'id': 1,
        'text': 'Seeing brown spots on rice leaves. Possible blast disease.',
        'lat': 11.0168,
        'lon': 76.9558,
        'tags': ['disease', 'rice', 'urgent'],
        'image': 'rice_leaves.jpg',
        'ndvi': 0.45,
        'weather': {'temperature': 28, 'humidity': 75, 'rainfall': 5},
        'alerts': ['blast warning in region']
    }
    
    result = system.process_observation(obs)
    print("Processing result:", json.dumps(result, indent=2))