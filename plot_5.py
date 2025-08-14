import argparse
import pandas as pd
import matplotlib.pyplot as plt

def plot_columns(data, x_col, y_cols, plot_type, title, xlabel, ylabel):
    plt.figure(figsize=(10, 6))

    for y_col in y_cols:
        if plot_type == 'line':
            plt.plot(data[x_col], data[y_col], marker='o', label=y_col)
        elif plot_type == 'scatter':
            plt.scatter(data[x_col], data[y_col], label=y_col)
        else:
            raise ValueError(f"Unsupported plot type: {plot_type}")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.show()

def main(file_path, x_col, y_cols, plot_type, title, xlabel, ylabel):
    # Load the data
    data = pd.read_csv(file_path)

    # Ensure y_cols is a list
    y_cols = y_cols.split(',')

    # Plot the specified columns
    plot_columns(data, x_col, y_cols, plot_type, title, xlabel, ylabel)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot specified columns from a data file.')
    parser.add_argument('--file_path', type=str, required=True, help='Path to the input data file.')
    parser.add_argument('--x_col', type=str, required=True, help='Column name for the x-axis.')
    parser.add_argument('--y_cols', type=str, required=True, help='Comma-separated column names for the y-axis.')
    parser.add_argument('--plot_type', type=str, default='line', choices=['line', 'scatter'], help='Type of plot: line or scatter.')
    parser.add_argument('--title', type=str, default='Custom Plot', help='Title of the plot.')
    parser.add_argument('--xlabel', type=str, default='X-axis', help='Label for the x-axis.')
    parser.add_argument('--ylabel', type=str, default='Y-axis', help='Label for the y-axis.')

    args = parser.parse_args()

    main(args.file_path, args.x_col, args.y_cols, args.plot_type, args.title, args.xlabel, args.ylabel)
