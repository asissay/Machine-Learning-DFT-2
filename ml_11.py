#  TDDFT training. Actual ml code!
# File contains dft column and calculating dft in this file is not necessary.
# ./run.sh -f output_new.csv -p 4 -t 8 -r 0.5 -c 5000 -m custom_model.h5 -s custom_scaler.joblib

# Use the below command to run 07/24/24
#bash run_4.sh -s ml_11.py -f updated_output_new.csv -p 3 -t 5 -r 0.1 -c 10000 -m tddft_new_model.h5 -a tddft_new_scaler.joblib 



import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import LearningRateScheduler
import joblib
import os
import concurrent.futures
import argparse
import time
import csv
import gc

# Function to load and process data in chunks
def load_and_process_data(file_path, portion, chunk_size):
    chunks = []
    dtype_spec = {
        'rotA': 'float32', 'rotB': 'float32', 'rotC': 'float32',
        'homo': 'float32', 'alpha': 'float32', 'U0': 'float32',
        'zpve': 'float32', 'lumo': 'float32', 'r2': 'float32',
        'U': 'float32', 'H': 'float32', 'G': 'float32',
        'Cv': 'float32', 'gap': 'float32', 'mu': 'float32', 'dft': 'float32'
    }
    
    print(f"Loading data with portion: {portion}")
    
    try:
        for chunk in pd.read_csv(file_path, chunksize=chunk_size, dtype=dtype_spec):
            required_columns = list(dtype_spec.keys())
            missing_columns = [col for col in required_columns if col not in chunk.columns]
            if missing_columns:
                raise ValueError(f"The following required columns are missing from the data: {', '.join(missing_columns)}")

            chunk.dropna(subset=required_columns, inplace=True)
            chunks.append(chunk.sample(frac=portion, random_state=42))

        data = pd.concat(chunks)
    except Exception as e:
        raise Exception(f"Error reading the file {file_path}: {e}")

    features = ['homo',  'dft', 'lumo',   'mu']
    target = 'gap'

    X = data[features].astype(np.float32)
    y = data[target].astype(np.float32)

    return X, y

# Main function
def main(file_path, num_processors, num_threads, portion, chunk_size, model_filename, scaler_filename):
    tf.config.threading.set_inter_op_parallelism_threads(num_threads)
    tf.config.threading.set_intra_op_parallelism_threads(num_threads)

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist. Please check the path.")

    print(f"Processing data with portion: {portion}, chunk_size: {chunk_size}")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processors) as executor:
        future = executor.submit(load_and_process_data, file_path, portion, chunk_size)
        X, y = future.result()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    joblib.dump(scaler, scaler_filename)

    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    def lr_schedule(epoch, lr):
        return lr * 1.1 if epoch < 10 else lr

    initial_learning_rate = 0.01
    optimizer = tf.keras.optimizers.Adam(learning_rate=initial_learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error')

    batch_size = 32
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(batch_size)
    test_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(batch_size)

    lr_scheduler = LearningRateScheduler(lr_schedule)

    start_time = time.time()
    history = model.fit(train_dataset, epochs=30, validation_data=test_dataset, callbacks=[lr_scheduler], verbose=1)
    end_time = time.time()

    loss = model.evaluate(test_dataset, verbose=1)
    print("Mean Squared Error on test set:", loss)

    model.save(model_filename)
    print(f"Model saved to {model_filename}")
    print(f"Scaler saved to {scaler_filename}")

    duration = end_time - start_time
    print(f"Training time: {duration:.2f} seconds")

    del X, y, X_train, X_test, y_train, y_test, train_dataset, test_dataset
    gc.collect()

    return duration, loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark model training with different configurations.")
    parser.add_argument("--file_path", type=str, default="updated_output_new.csv", help="Path to the CSV file containing the data.")
    parser.add_argument("--num_processors", type=int, default=3, help="Number of processors to use for parallel processing.")
    parser.add_argument("--num_threads", type=int, default=5, help="Number of threads to use for TensorFlow operations.")
    parser.add_argument("--portion", type=float, default=1.0, help="Portion of the data to use for training (between 0 and 1).")
    parser.add_argument("--chunk_size", type=int, default=10000, help="Chunk size for processing the data.")
    parser.add_argument("--model_filename", type=str, default="./trained_model_benchmark.h5", help="Filename for saving the trained model.")
    parser.add_argument("--scaler_filename", type=str, default="./scaler_benchmark.joblib", help="Filename for saving the scaler.")
    args = parser.parse_args()

    print(f"Running with the following parameters:\nFile Path: {args.file_path}\nNumber of Processors: {args.num_processors}\nNumber of Threads: {args.num_threads}\nPortion: {args.portion}\nChunk Size: {args.chunk_size}\nModel Filename: {args.model_filename}\nScaler Filename: {args.scaler_filename}")

    duration, loss = main(
        args.file_path, args.num_processors, args.num_threads, 
        args.portion, args.chunk_size, args.model_filename, args.scaler_filename
    )
    
    with open('benchmark_results.csv', mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([args.num_processors, args.num_threads, args.portion, args.chunk_size, duration, loss])
