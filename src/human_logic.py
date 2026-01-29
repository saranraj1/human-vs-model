
import numpy as np
import pandas as pd

def human_decision(input_data):
    """
    Placeholder for human logic decision making.
    """
    return "Decision placeholder"

class HumanExpertHeuristic:
    """
    A research-grade proxy for human intuition.
    Simulates a 'Rule of Thumb' decision process to contrast 
    against the AI Golden Model.
    """
    
    def __init__(self, baseline_multiplier=45000):
        self.multiplier = baseline_multiplier

    def predict(self, df):
        """
        Calculates price based on three human-centric heuristics:
        1. Economic Anchor: Price scales directly with income.
        2. Modernity Premium: Bonus for houses under 10 years old.
        3. Density Penalty: Discount for overcrowded areas (high occupancy).
        """
        # Ensure we are working on a copy to prevent side effects
        data = df.copy()
        
        # Rule 1: The '80/20' Rule (Income is the main driver for humans)
        # Most humans simplify: "Better neighborhood income = better price"
        estimate = data['median_income'] * self.multiplier
        
        # Rule 2: Luxury/Modernity Heuristic
        # Houses < 10 years old get a 15% 'Modernity Premium'
        modernity_mask = data['housing_median_age'] < 10
        estimate[modernity_mask] *= 1.15
        
        # Rule 3: Quality of Life Heuristic
        # High density (ave_occup > 4.5) results in a 10% 'Congestion Penalty'
        if 'ave_occup' not in data.columns and 'population' in data.columns and 'households' in data.columns:
             data['ave_occup'] = data['population'] / data['households']
             
        if 'ave_occup' in data.columns:
            density_mask = data['ave_occup'] > 4.5
            estimate[density_mask] *= 0.90
        
        return estimate

    def get_decision_profile(self, df):
        """
        Returns a summary of how the 'Human' arrived at their decisions.
        Used for the Alignment Audit in Project #5.
        """
        preds = self.predict(df)
        return {
            'mean_prediction': preds.mean(),
            'max_prediction': preds.max(),
            'std_deviation': preds.std()
        }
