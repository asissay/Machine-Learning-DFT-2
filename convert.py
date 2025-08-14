import pandas as pd

def append_column_from_fixed_width(source_file, target_file, column_name, new_column_name=None, output_file='updated_predictions.csv'):
    # Read the source file using delim_whitespace=True to handle fixed-width format
    source_df = pd.read_csv(source_file, delim_whitespace=True, header=0)
    print(f"Columns in source file ({source_file}): {source_df.columns.tolist()}")
    
    # Read the target file
    target_df = pd.read_csv(target_file)
    print(f"Columns in target file ({target_file}): {target_df.columns.tolist()}")
    
    # Check if the column exists in the source file
    if column_name not in source_df.columns:
        raise Exception(f"Column '{column_name}' not found in the source file.")
    
    # If new column name is not provided, use the original column name
    if new_column_name is None:
        new_column_name = column_name
    
    # Append the column to the target file
    target_df[new_column_name] = source_df[column_name].values
    
    # Save the updated dataframe to a new CSV file
    target_df.to_csv(output_file, index=False)
    print(f"Column '{column_name}' from '{source_file}' has been appended to '{target_file}' and saved as '{output_file}'.")

# Example usage
source_file = 'ch4_junk_1'  # Replace with the actual source file path
target_file = 'predictions_redone.csv'  # Replace with the actual target file path
column_name = 'time'  # Replace with the actual column name in the source file
new_column_name = 'time'  # Replace with the desired new column name in the target file (optional)

append_column_from_fixed_width(source_file, target_file, column_name, new_column_name)
