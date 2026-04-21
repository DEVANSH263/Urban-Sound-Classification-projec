"""
Fuzzy Logic Module for Sound Classification
Implements fuzzy inference system to classify sounds with confidence scores
"""

import numpy as np
from typing import Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class FuzzyMembership:
    """Defines fuzzy membership function parameters"""
    low_center: float
    low_width: float
    medium_center: float
    medium_width: float
    high_center: float
    high_width: float


class FuzzyLogicClassifier:
    """Fuzzy logic system for sound classification"""
    
    # Sound categories (UrbanSound8K dataset)
    SOUND_CLASSES = [
        'dog_bark',
        'siren',
        'car_horn',
        'drilling',
        'gun_shot',
        'engine_idling',
        'children_playing',
        'air_conditioner',
        'street_music',
        'jackhammer'
    ]
    
    def __init__(self):
        """Initialize fuzzy classifier with default membership functions"""
        self.memberships = {
            'pitch': FuzzyMembership(
                low_center=0.2, low_width=0.1,
                medium_center=0.5, medium_width=0.15,
                high_center=0.8, high_width=0.1
            ),
            'energy': FuzzyMembership(
                low_center=0.2, low_width=0.1,
                medium_center=0.5, medium_width=0.15,
                high_center=0.8, high_width=0.1
            ),
            'noisiness': FuzzyMembership(
                low_center=0.2, low_width=0.1,
                medium_center=0.5, medium_width=0.15,
                high_center=0.8, high_width=0.1
            ),
            'spectral_feature': FuzzyMembership(
                low_center=0.2, low_width=0.1,
                medium_center=0.5, medium_width=0.15,
                high_center=0.8, high_width=0.1
            )
        }
        
        # Fuzzy rules: (feature_conditions) -> sound_class
        self.rules = self._initialize_rules()
    
    def triangular_membership(self, x: float, center: float, width: float) -> float:
        """
        Triangular membership function
        
        Degree of membership ranges from 0 to 1
        Peak at center, decreases linearly with distance
        
        Args:
            x: Input value [0, 1]
            center: Center of triangular function
            width: Width (half-width of base)
            
        Returns:
            Membership degree [0, 1]
        """
        distance = abs(x - center)
        if distance >= width:
            return 0.0
        return 1.0 - (distance / width)
    
    def get_membership(self, value: float, feature: str, level: str) -> float:
        """
        Get membership degree for a feature at a linguistic level
        
        Args:
            value: Feature value [0, 1]
            feature: Feature name ('pitch', 'energy', etc.)
            level: Linguistic level ('low', 'medium', 'high')
            
        Returns:
            Membership degree [0, 1]
        """
        membership_params = self.memberships[feature]
        
        if level == 'low':
            return self.triangular_membership(value, membership_params.low_center, membership_params.low_width)
        elif level == 'medium':
            return self.triangular_membership(value, membership_params.medium_center, membership_params.medium_width)
        elif level == 'high':
            return self.triangular_membership(value, membership_params.high_center, membership_params.high_width)
        
        return 0.0
    
    def _initialize_rules(self) -> List[Dict]:
        """
        Define fuzzy rules for sound classification (UrbanSound8K classes)
        
        Each rule maps conditions to a sound class with a confidence weight
        Rules are based on typical acoustic characteristics of urban sounds
        
        Returns:
            List of fuzzy rules
        """
        rules = [
            # Dog bark: high energy, high pitch, low noisiness
            {
                'conditions': [('energy', 'high'), ('pitch', 'high')],
                'class': 'dog_bark',
                'weight': 0.95
            },
            # Siren: high energy, high pitch, medium noisiness
            {
                'conditions': [('energy', 'high'), ('pitch', 'high'), ('noisiness', 'medium')],
                'class': 'siren',
                'weight': 0.90
            },
            # Car horn: high energy, high-medium pitch, low-medium noisiness
            {
                'conditions': [('energy', 'high'), ('pitch', 'high'), ('noisiness', 'low')],
                'class': 'car_horn',
                'weight': 0.85
            },
            # Drilling: high energy, medium pitch, high noisiness
            {
                'conditions': [('energy', 'high'), ('pitch', 'medium'), ('noisiness', 'high')],
                'class': 'drilling',
                'weight': 0.88
            },
            # Gun shot: very high energy, sudden burst, high spectral energy
            {
                'conditions': [('energy', 'high'), ('spectral_feature', 'high')],
                'class': 'gun_shot',
                'weight': 0.80
            },
            # Engine idling: medium-high energy, low pitch, medium noisiness
            {
                'conditions': [('energy', 'medium'), ('pitch', 'low'), ('noisiness', 'medium')],
                'class': 'engine_idling',
                'weight': 0.82
            },
            # Children playing: high energy, high pitch, high noisiness
            {
                'conditions': [('energy', 'high'), ('pitch', 'high'), ('noisiness', 'high')],
                'class': 'children_playing',
                'weight': 0.88
            },
            # Air conditioner: medium energy, low pitch, high noisiness
            {
                'conditions': [('energy', 'medium'), ('pitch', 'low'), ('noisiness', 'high')],
                'class': 'air_conditioner',
                'weight': 0.85
            },
            # Street music: high energy, varied pitch, low noisiness
            {
                'conditions': [('energy', 'high'), ('noisiness', 'low')],
                'class': 'street_music',
                'weight': 0.83
            },
            # Jackhammer: very high energy, medium-high pitch, very high noisiness + spectral
            {
                'conditions': [('energy', 'high'), ('noisiness', 'high'), ('spectral_feature', 'medium')],
                'class': 'jackhammer',
                'weight': 0.87
            }
        ]
        return rules
    
    def evaluate_rule(self, features: Dict[str, float], rule: Dict) -> float:
        """
        Evaluate a fuzzy rule against input features
        
        Args:
            features: Feature dictionary from feature extraction
            rule: Fuzzy rule to evaluate
            
        Returns:
            Rule firing strength [0, 1]
        """
        # AND operation: minimum membership degree
        firing_strength = 1.0
        
        for feature_name, level in rule['conditions']:
            membership_degree = self.get_membership(
                features[feature_name],
                feature_name,
                level
            )
            firing_strength = min(firing_strength, membership_degree)
        
        return firing_strength * rule['weight']
    
    def classify(self, features: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        """
        Classify sound using fuzzy logic
        
        Args:
            features: Extracted audio features
            
        Returns:
            Tuple of (predicted_class, confidence, class_confidences)
        """
        class_strengths = {sound_class: 0.0 for sound_class in self.SOUND_CLASSES}
        
        # Evaluate all rules
        for rule in self.rules:
            firing_strength = self.evaluate_rule(features, rule)
            sound_class = rule['class']
            class_strengths[sound_class] = max(class_strengths[sound_class], firing_strength)
        
        # Normalize class strengths to get confidence scores
        max_strength = max(class_strengths.values()) if max(class_strengths.values()) > 0 else 1.0
        confidences = {cls: strength / max_strength for cls, strength in class_strengths.items()}
        
        # Get predicted class
        predicted_class = max(confidences, key=confidences.get)
        confidence = confidences[predicted_class]
        
        return predicted_class, confidence, confidences
    
    def set_membership_parameters(self, feature: str, params: FuzzyMembership):
        """
        Set membership function parameters (used by GA for optimization)
        
        Args:
            feature: Feature name
            params: FuzzyMembership object with new parameters
        """
        self.memberships[feature] = params
    
    def get_membership_parameters(self) -> Dict[str, Tuple[float, ...]]:
        """
        Get all membership parameters as tuples (for GA encoding)
        
        Returns:
            Dictionary of membership parameters
        """
        params = {}
        for feature, membership in self.memberships.items():
            params[feature] = (
                membership.low_center, membership.low_width,
                membership.medium_center, membership.medium_width,
                membership.high_center, membership.high_width
            )
        return params
    
    def set_membership_from_tuple(self, feature: str, params_tuple: Tuple[float, ...]):
        """
        Set membership parameters from tuple (used by GA)
        
        Args:
            feature: Feature name
            params_tuple: (low_c, low_w, med_c, med_w, high_c, high_w)
        """
        self.memberships[feature] = FuzzyMembership(
            low_center=params_tuple[0],
            low_width=params_tuple[1],
            medium_center=params_tuple[2],
            medium_width=params_tuple[3],
            high_center=params_tuple[4],
            high_width=params_tuple[5]
        )
