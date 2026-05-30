import pandas as pd

# Load the three datasets
zero = pd.read_csv('zero_shot_final_result.csv')
one  = pd.read_csv('one_shot_final_result.csv')
few  = pd.read_csv('few_shot_final_result.csv')

# Columns to merge on
keys = ['Top_K', 'Top_P', 'Temperature']

# Columns that get a suffix (the results, not the shared keys)
val_cols = ['ID', 'Usefulness', 'Num_Clusters', 'Originality']

# Rename result columns with prompting-method suffix
zero = zero.rename(columns={c: f"{c}_zero_shot" for c in val_cols})
one  = one.rename(columns={c: f"{c}_one_shot"  for c in val_cols})
few  = few.rename(columns={c: f"{c}_few_shot"  for c in val_cols})

# Outer merge on the three shared parameter columns
merged = zero.merge(one, on=keys, how='outer').merge(few, on=keys, how='outer')
merged = merged.sort_values(keys).reset_index(drop=True)

# Save
merged.to_csv('merged_final_results.csv', index=False)
print(f"Done — {len(merged)} rows, {len(merged.columns)} columns")