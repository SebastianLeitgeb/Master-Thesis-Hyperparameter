import pandas as pd

# 1. Load the data
df_gpt = pd.read_csv('zero_shot_usefulness_gpt.csv', header=None)
df_gemini = pd.read_csv('zero_shot_usefulness_gemini.csv', header=None)
df_claude = pd.read_csv('zero_shot_usefulness_claude.csv', header=None)

# 2. Extract the ID (Column 0) and the Last Column
df_gpt_sub = df_gpt.iloc[:, [0, -1]].copy()
df_gpt_sub.columns = ['ID', 'GPT_Value']

df_gemini_sub = df_gemini.iloc[:, [0, -1]].copy()
df_gemini_sub.columns = ['ID', 'Gemini_Value']

df_claude_sub = df_claude.iloc[:, [0, -1]].copy()
df_claude_sub.columns = ['ID', 'Claude_Value']

# 3. Sort each dataset independently by the ID
df_gpt_sub = df_gpt_sub.sort_values(by='ID').reset_index(drop=True)
df_gemini_sub = df_gemini_sub.sort_values(by='ID').reset_index(drop=True)
df_claude_sub = df_claude_sub.sort_values(by='ID').reset_index(drop=True)

# 4. Merge them using the ID as the matching key. 
# We use an 'outer' merge so that if an ID exists in one file but not another, 
# it will leave a blank space instead of quietly deleting the whole row.
merged_df = df_gpt_sub.merge(df_gemini_sub, on='ID', how='outer')\
                      .merge(df_claude_sub, on='ID', how='outer')

# 5. Sort the final combined dataset by ID to ensure it counts up cleanly (e.g., 1, 2, 3...)
merged_df = merged_df.sort_values(by='ID').reset_index(drop=True)

# 6. Add mean of GPT, Gemini, Claude values
merged_df['Mean_Value'] = merged_df[['GPT_Value', 'Gemini_Value', 'Claude_Value']].mean(axis=1).round(2)

# 7. Save the perfectly sorted and matched file
merged_df.to_csv('merged_usefulness_sorted.csv', index=False)