import pandas as pd

# Load both datasets
fake_df = pd.read_csv('data/Fake.csv')
true_df = pd.read_csv('data/True.csv')

# Add a label column to both
fake_df['label'] = 0  # 0 for fake news
true_df['label'] = 1  # 1 for real news

# Combine both into one DataFrame
combined_df = pd.concat([fake_df, true_df], ignore_index=True)

# Shuffle the combined dataset (optional but good)
combined_df = combined_df.sample(frac=1).reset_index(drop=True)

# Save it as train.csv
combined_df.to_csv('data/train.csv', index=False)

print("✅ Combined and saved as data/train.csv")
