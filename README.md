# DSCI 552 - Final Project

Transfer learning for image classification of seven scene types: buildings, desert, forest,
glacier, mountain, sea and street. ResNet50, ResNet101, EfficientNetB0 and VGG16 pre-trained on
ImageNet are used as frozen feature extractors, and the training images are augmented with random
crop, flip, rotation, zoom, translation and contrast. A new dense ReLU layer with batch
normalization, 20% dropout and a softmax output layer is trained on the penultimate-layer features
of each network, with early stopping on a 20% validation split. The four networks are compared by
precision, recall, F1 score, AUC and McNemar's test.

Name: Mohammad Hasnain Raza
GitHub Username: hasnainrazaa03
USC ID: 1259246355

## Structure

```
data/seg_train/<class>/   16034 training images in seven class folders
data/seg_test/<class>/    3400 test images in the same seven class folders
notebook/                 Raza_MohammadHasnain_FinalProject.ipynb
requirements.txt          package versions used
```

## Running the notebook

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd notebook
jupyter notebook Raza_MohammadHasnain_FinalProject.ipynb
```

The notebook reads the images with relative paths such as `../data/seg_train/forest/`,
so it runs from the `notebook` folder without any change. The ImageNet weights of the four
networks (about 860 MB) are downloaded on the first run. On a laptop CPU the notebook takes
about 100 minutes to run, most of it to extract the features of the original and augmented images.
