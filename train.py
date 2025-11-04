from fastai.vision.all import *
from pathlib import Path

# Set the path to your data folder containing 'cat' and 'not_cat' subfolders
path = Path('data')

cat_files = get_image_files(path/'cat')
not_cat_files = get_image_files(path/'not_cat')

print(f"Found {len(cat_files)} cat images")
print(f"Found {len(not_cat_files)} not_cat images")

if len(cat_files) > 0:
    print(f"First cat image: {cat_files[0]}")
if len(not_cat_files) > 0:
    print(f"First not_cat image: {not_cat_files[0]}")

# Create a DataBlock that defines how to load and process your images
# - ImageBlock: tells fastai we're working with images
# - CategoryBlock: tells fastai this is a classification problem (cat vs not_cat)
# - get_items=get_image_files: find all image files in the folders
# - splitter: randomly split data into 80% training, 20% validation
# - get_y=parent_label: use the folder name as the label (cat or not_cat)
# - item_tfms: resize all images to 192x192 pixels for consistency
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    get_y=parent_label,
    item_tfms=[Resize(192, method='squish')]
)

# Create DataLoaders from the DataBlock
# DataLoaders organize your images into batches for training
# bs=32 means process 32 images at a time
dls = dblock.dataloaders(path, bs=32)

# Create a neural network model using transfer learning
# - resnet18: use a pre-trained ResNet18 model (trained on millions of images)
# - metrics=error_rate: track how many predictions are wrong during training
learn = vision_learner(dls, resnet18, metrics=error_rate)

# Train the model for 4 epochs (4 passes through all your images)
# fine_tune adapts the pre-trained model to your specific cat/not_cat task
learn.fine_tune(4)

# Save the trained model to a file so you can use it later without retraining
learn.export('cat_classifier.pkl')

print("Training complete! Model saved as 'cat_classifier.pkl'")