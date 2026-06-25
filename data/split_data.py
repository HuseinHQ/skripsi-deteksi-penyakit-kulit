import splitfolders

# Tentukan folder sumber (master dataset)
input_folder = "./data/dataset_master"

# Skenario 1: 80% Train, 10% Validation, 10% Test
print("Membuat pembagian 80:10:10...")
splitfolders.ratio(
    input_folder, 
    output="./data/dataset_1_1_1", # Nama folder output
    seed=42,                   # Seed agar hasil acaknya selalu konsisten
    ratio=(1/3, 1/3, 1/3),     # Format: (Train, Validation, Test)
    group_prefix=None
)

# # Skenario 2: 70% Train, 15% Validation, 15% Test
# print("Membuat pembagian 70:15:15...")
# splitfolders.ratio(
#     input_folder, 
#     output="dataset_70_15_15", 
#     seed=42, 
#     ratio=(0.7, 0.15, 0.15), 
#     group_prefix=None
# )

# # Skenario 3: 60% Train, 20% Validation, 20% Test
# print("Membuat pembagian 60:20:20...")
# splitfolders.ratio(
#     input_folder, 
#     output="dataset_60_20_20", 
#     seed=42, 
#     ratio=(0.6, 0.2, 0.2), 
#     group_prefix=None
# )

print("Semua skenario dataset berhasil dibuat!")