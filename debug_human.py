
import pandas as pd
from src.human_logic import HumanExpertHeuristic
from src.data_utils import load_data

try:
    df = load_data('data/processed/housing_cleaned.csv')
    print("Columns:", df.columns.tolist())
    
    human = HumanExpertHeuristic()
    preds = human.predict(df.head(10))
    print("Predictions:", preds)
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
