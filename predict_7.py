import argparse
import os
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from joblib import load
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')

def process_custom_data(file_path):
    data = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            parts = line.split()
            if len(parts) == 8 and parts[0] == 'Vector':
                try:
                    homo = float(parts[3])
                    lumo = float(parts[5])
                    dft = float(parts[6])
                    mu = float(parts[7])
                    data.append([homo, dft, lumo, mu])
                except ValueError as e:
                    print(f"Skipping line due to error: {e}")
                    continue
    if not data:
        raise Exception("No valid data found in the file.")
    return pd.DataFrame(data, columns=['homo', 'dft', 'lumo', 'mu'])

def main(file_path, model_filename, scaler_filename, output_filename):
    print(f"Running the model with the following configuration:")
    print(f"File Path: {file_path}")
    print(f"Model Filename: {model_filename}")
    print(f"Scaler Filename: {scaler_filename}")

    if not (os.path.exists(model_filename) and os.path.exists(scaler_filename)):
        raise Exception("Model or scaler file not found. Please provide valid paths.")

    # Load the model and scaler
    model = load_model(model_filename)
    scaler = load(scaler_filename)

    # Process the custom data format
    new_data = process_custom_data(file_path)

    # Calculate the tddft_gap
    new_data['tddft_gap'] = new_data['lumo'] - new_data['homo']

    # Scale the new data
    scaled_data = scaler.transform(new_data[['homo', 'dft', 'lumo', 'mu']])

    # Make predictions
    predictions = model.predict(scaled_data).flatten()

    # Calculate the difference between tddft_gap and predicted_gap
    new_data['predicted_gap'] = predictions
    new_data['gap_difference'] = new_data['tddft_gap'] - new_data['predicted_gap']

    # Calculate the MSE for each prediction
    new_data['mse'] = (new_data['gap_difference'] ** 2)

    # Save the predictions to the output file
    new_data.to_csv(output_filename, index=False)

    print(f"Predictions saved to {output_filename}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict using a trained model.')
    parser.add_argument('--file_path', type=str, required=True, help='Path to the input file.')
    parser.add_argument('--model_filename', type=str, required=True, help='Path to the trained model file.')
    parser.add_argument('--scaler_filename', type=str, required=True, help='Path to the scaler file.')
    parser.add_argument('--output_filename', type=str, required=True, help='Path to save the predictions.')

    args = parser.parse_args()

    main(args.file_path, args.model_filename, args.scaler_filename, args.output_filename)
