from fastai.vision.all import *
from pathlib import Path

# Set up folder structure
path = Path('data')
(path/'cat').mkdir(parents=True, exist_ok=True)
(path/'not_cat').mkdir(parents=True, exist_ok=True)

# Load images and train
dls = ImageDataLoaders.from_folder(path, item_tfms=Resize(192))
#creates an AI model using ResNet18 (a pre-trained neural network)
learn = vision_learner(dls, resnet18, metrics=error_rate)
#trains model for 4 epochs
learn.fine_tune(4)

# Save the model
learn.export('cat_classifier.pkl')