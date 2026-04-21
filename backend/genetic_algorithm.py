"""
Genetic Algorithm Module for Fuzzy Logic Optimization
Optimizes fuzzy membership functions and rule parameters using GA
"""

import numpy as np
from typing import List, Tuple, Dict, Callable
import random
from fuzzy_logic import FuzzyLogicClassifier, FuzzyMembership


class Individual:
    """Represents a candidate solution (fuzzy parameter set) in GA"""
    
    def __init__(self, genes: np.ndarray = None, gene_size: int = 24):
        """
        Initialize individual
        
        Args:
            genes: Chromosome (fuzzy parameters), if None, random initialization
            gene_size: Size of chromosome (6 params × 4 features = 24)
        """
        if genes is None:
            # Initialize with random values in [0.1, 0.9]
            self.genes = np.random.uniform(0.1, 0.9, gene_size)
        else:
            self.genes = genes.copy()
        
        self.fitness = 0.0
    
    def mutate(self, mutation_rate: float = 0.1, mutation_std: float = 0.05):
        """
        Mutate individual by adding Gaussian noise to genes
        
        Args:
            mutation_rate: Probability of mutating each gene
            mutation_std: Standard deviation of Gaussian noise
        """
        for i in range(len(self.genes)):
            if random.random() < mutation_rate:
                self.genes[i] += np.random.normal(0, mutation_std)
                self.genes[i] = np.clip(self.genes[i], 0.01, 0.99)
    
    def copy(self):
        """Create a copy of this individual"""
        return Individual(self.genes.copy())


class GeneticAlgorithm:
    """Genetic Algorithm for optimizing fuzzy logic parameters"""
    
    def __init__(
        self,
        fuzzy_classifier: FuzzyLogicClassifier,
        population_size: int = 20,
        generations: int = 50,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8
    ):
        """
        Initialize GA optimizer
        
        Args:
            fuzzy_classifier: FuzzyLogicClassifier instance to optimize
            population_size: Size of population
            generations: Number of generations to evolve
            mutation_rate: Mutation probability
            crossover_rate: Crossover probability
        """
        self.fuzzy_classifier = fuzzy_classifier
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        
        self.population = []
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_individual = None
    
    def genes_to_fuzzy_params(self, genes: np.ndarray) -> Dict[str, FuzzyMembership]:
        """
        Convert chromosome (genes) to fuzzy parameters
        
        Genes layout: [pitch_params (6), energy_params (6), noisiness_params (6), spectral_params (6)]
        Each feature has 6 params: [low_c, low_w, med_c, med_w, high_c, high_w]
        
        Args:
            genes: Chromosome array
            
        Returns:
            Dictionary mapping feature names to FuzzyMembership objects
        """
        features = ['pitch', 'energy', 'noisiness', 'spectral_feature']
        params = {}
        
        for i, feature in enumerate(features):
            start_idx = i * 6
            params[feature] = FuzzyMembership(
                low_center=genes[start_idx],
                low_width=genes[start_idx + 1],
                medium_center=genes[start_idx + 2],
                medium_width=genes[start_idx + 3],
                high_center=genes[start_idx + 4],
                high_width=genes[start_idx + 5]
            )
        
        return params
    
    def evaluate_fitness(self, individual: Individual, training_data: List[Tuple]) -> float:
        """
        Evaluate fitness of an individual
        
        Fitness = (Correct Predictions / Total Samples) × 100
        
        Args:
            individual: Individual to evaluate
            training_data: List of (features_dict, true_label) tuples
            
        Returns:
            Fitness score [0, 100]
        """
        # Set fuzzy parameters from genes
        fuzzy_params = self.genes_to_fuzzy_params(individual.genes)
        for feature, params in fuzzy_params.items():
            self.fuzzy_classifier.set_membership_parameters(feature, params)
        
        # Test on training data
        correct = 0
        for features, true_label in training_data:
            predicted_class, _, _ = self.fuzzy_classifier.classify(features)
            if predicted_class == true_label:
                correct += 1
        
        fitness = (correct / len(training_data)) * 100 if training_data else 0
        individual.fitness = fitness
        return fitness
    
    def selection(self) -> Tuple[Individual, Individual]:
        """
        Tournament selection (select 2 individuals for crossover)
        
        Returns:
            Tuple of two selected individuals
        """
        tournament_size = 3
        
        def tournament():
            selected = random.sample(self.population, tournament_size)
            return max(selected, key=lambda ind: ind.fitness)
        
        return tournament(), tournament()
    
    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        Perform uniform crossover
        
        Each gene is randomly selected from one of the parents
        
        Args:
            parent1: First parent
            parent2: Second parent
            
        Returns:
            Tuple of two offspring
        """
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        child1_genes = np.zeros_like(parent1.genes)
        child2_genes = np.zeros_like(parent2.genes)
        
        for i in range(len(parent1.genes)):
            if random.random() < 0.5:
                child1_genes[i] = parent1.genes[i]
                child2_genes[i] = parent2.genes[i]
            else:
                child1_genes[i] = parent2.genes[i]
                child2_genes[i] = parent1.genes[i]
        
        return Individual(child1_genes), Individual(child2_genes)
    
    def evolve(self, training_data: List[Tuple]) -> Dict:
        """
        Run GA optimization for given number of generations
        
        Args:
            training_data: List of (features_dict, true_label) tuples
            
        Returns:
            Dictionary with optimization history and best solution
        """
        if not training_data:
            raise ValueError("No training data provided")
        
        # Initialize population
        self.population = [Individual() for _ in range(self.population_size)]
        
        # Evaluate initial population
        for individual in self.population:
            self.evaluate_fitness(individual, training_data)
        
        # Evolution loop
        for generation in range(self.generations):
            # Track fitness statistics
            fitness_values = [ind.fitness for ind in self.population]
            best_fitness = max(fitness_values)
            avg_fitness = np.mean(fitness_values)
            
            self.best_fitness_history.append(best_fitness)
            self.avg_fitness_history.append(avg_fitness)
            
            # Keep track of best individual
            best_ind = max(self.population, key=lambda ind: ind.fitness)
            if self.best_individual is None or best_ind.fitness > self.best_individual.fitness:
                self.best_individual = best_ind.copy()
            
            # Create new population
            new_population = []
            
            # Elitism: keep top individuals
            elite_size = max(1, int(self.population_size * 0.1))
            elite = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)[:elite_size]
            new_population.extend(elite)
            
            # Generate offspring
            while len(new_population) < self.population_size:
                parent1, parent2 = self.selection()
                child1, child2 = self.crossover(parent1, parent2)
                child1.mutate(self.mutation_rate)
                child2.mutate(self.mutation_rate)
                
                self.evaluate_fitness(child1, training_data)
                self.evaluate_fitness(child2, training_data)
                
                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)
            
            self.population = new_population[:self.population_size]
            
            print(f"Generation {generation + 1}/{self.generations} - "
                  f"Best Fitness: {best_fitness:.2f}%, Avg Fitness: {avg_fitness:.2f}%")
        
        return {
            'best_fitness': self.best_fitness_history[-1],
            'best_individual': self.best_individual,
            'fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history
        }
    
    def apply_best_solution(self):
        """Apply best found solution to fuzzy classifier"""
        if self.best_individual is None:
            raise ValueError("No evolution performed yet")
        
        fuzzy_params = self.genes_to_fuzzy_params(self.best_individual.genes)
        for feature, params in fuzzy_params.items():
            self.fuzzy_classifier.set_membership_parameters(feature, params)
    
    def get_optimization_progress(self) -> Dict[str, List[float]]:
        """
        Get optimization progress data for visualization
        
        Returns:
            Dictionary with fitness history for plotting
        """
        return {
            'best_fitness': self.best_fitness_history,
            'avg_fitness': self.avg_fitness_history
        }
