
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class XAIEngine:
    def __init__(self, model, background_data=None):
        """
        model: Trained model with .predict method
        background_data: Optional background data for SHAP (needed for KernelExplainer or DeepExplainer, 
                         not strictly for TreeExplainer but good practice)
        """
        self.model = model
        self.background_data = background_data
        self.explainer = None

    def fit_explainer(self):
        """
        Initialize the SHAP explainer.
        """
        print("Initializing SHAP explainer...")
        try:
            # Try TreeExplainer first (fast for Trees)
            # Note: shap.TreeExplainer explicitly works for XGBoost, LightGBM, CatBoost, Sklearn Trees
            self.explainer = shap.TreeExplainer(self.model)
        except Exception as e:
            print(f"TreeExplainer failed: {e}. Falling back to default Explainer.")
            # Fallback to KernelExplainer (slow but generic) - simplify for now or assume Tree
            # Or use Explainer which auto-detects
            if self.background_data is not None:
                self.explainer = shap.Explainer(self.model, self.background_data)
            else:
                self.explainer = shap.Explainer(self.model)

    def explain_local(self, X_instance):
        """
        Explain a single instance or a batch of instances.
        Returns SHAP values.
        """
        if self.explainer is None:
            self.fit_explainer()
        
        # shap_values is an Explanation object in newer SHAP versions
        shap_values = self.explainer(X_instance)
        return shap_values

    def get_top_reasons(self, shap_values, feature_names, top_n=5):
        """
        Extract top N features driving the decision.
        Expects shap_values for a single instance or handles the first one.
        """
        # If shap_values is an Explanation object, get .values
        if hasattr(shap_values, 'values'):
            vals = shap_values.values
        else:
            vals = shap_values
            
        # If batch, take average absolute or just first? 
        # Usually looking for specific instance explanation.
        if len(vals.shape) > 1:
            vals = vals[0]
            
        # Create dataframe of contributions
        importance = pd.DataFrame({
            'feature': feature_names,
            'shap_value': vals,
            'abs_shap_value': np.abs(vals)
        })
        
        top_reasons = importance.sort_values('abs_shap_value', ascending=False).head(top_n)
        return top_reasons
