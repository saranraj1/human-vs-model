
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from data_utils import load_data, save_data

def main():
    print("Setting up project data...")
    # Load raw/sklearn data
    df = load_data()
    
    # Save to processed
    output_path = "data/processed/housing_cleaned.csv"
    save_data(df, output_path)
    print("Project data setup complete.")

if __name__ == "__main__":
    main()
