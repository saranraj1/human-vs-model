# Human vs. Model Decision: The Turing Test for Logic

## Project Overview
This project compares a "Golden" AI Model (Random Forest) against a simulated "Human Expert" heuristic to identify Cognitive Misalignment. We aim to find cases where the model is "right for the wrong reasons" or behaving autonomously in ways humans wouldn't.

## Project Structure
- `src/`: Source code for Human Logic, XAI Engine, and Data Utils.
- `notebooks/`:
  - `01_human_baseline.ipynb`: Implements and tests the Human Proxy heuristics.
  - `02_ai_interpretability.ipynb`: Uses SHAP to explain the AI Model's decisions.
  - `03_decision_conflict.ipynb`: Identifies disagreements (>20%) between Human and AI.
- `data/`:
  - `raw/`: Original California Housing data.
  - `processed/`: Cleaned data.
  - `decisions/`: Generated logs of conflicts.
- `models/`: Contains the pre-trained `golden_model.pkl`.

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Setup data:
   ```bash
   python setup_project.py
   ```

## Execution
Run the notebooks in order:
1. `notebooks/01_human_baseline.ipynb`
2. `notebooks/02_ai_interpretability.ipynb`
3. `notebooks/03_decision_conflict.ipynb`

## Results
- **Conflict Analysis**: Found significant disagreement samples (>11,000 cases).
- **Artifacts**: Conflict samples saved to `data/decisions/conflict_samples.csv`.
