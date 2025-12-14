import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# -----------------------------
# Paths
# -----------------------------
data_dir = r"C:\Users\HP\skin cancer\skin data image"

part1_dir = os.path.join(data_dir, "HAM10000_images_part_1")
part2_dir = os.path.join(data_dir, "HAM10000_images_part_2")
metadata_path = os.path.join(data_dir, "HAM10000_metadata.csv")

# -----------------------------
# Read metadata
# -----------------------------
df = pd.read_csv(metadata_path)

# ✅ Only keep columns we need
df = df[['image_id', 'dx']]

# Add full image path column
def get_image_path(image_id):
    part1_path = os.path.join(part1_dir, image_id + ".jpg")
    part2_path = os.path.join(part2_dir, image_id + ".jpg")
    if os.path.exists(part1_path):
        return part1_path
    elif os.path.exists(part2_path):
        return part2_path
    else:
        return None

df['image_path'] = df['image_id'].apply(get_image_path)
df = df.dropna(subset=['image_path'])  # Drop images not found

# -----------------------------
# Train/Validation/Test Split
# -----------------------------
train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df['dx'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=42)

splits = {
    "train": train_df,
    "val": val_df,
    "test": test_df
}

# -----------------------------
# Create folders and copy images
# -----------------------------
output_dir = r"C:\Users\HP\skin cancer\processed_data"

for split_name, split_df in splits.items():
    for dx_class in split_df['dx'].unique():
        class_dir = os.path.join(output_dir, split_name, dx_class)
        os.makedirs(class_dir, exist_ok=True)

    for _, row in split_df.iterrows():
        class_dir = os.path.join(output_dir, split_name, row['dx'])
        shutil.copy(row['image_path'], os.path.join(class_dir, row['image_id'] + ".jpg"))

print("✅ Dataset split completed! Images saved in:", output_dir)
