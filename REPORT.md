# Plant Disease Detection Project Report

## Objective

Build an accessible browser application that classifies a leaf image into a known PlantVillage category and displays the model score and a visual explanation. The brief sets a target above 90 percent accuracy. Achievement must be established through held-out evaluation.

## Dataset

The supplied archive contains image folders organized by plant and condition. Folder names become class labels in alphabetical order. The preparation script extracts JPG and PNG files. Training resizes images to 224 by 224 pixels and applies ImageNet mean and standard deviation normalization after conversion to tensors. Training augmentation includes horizontal flips, rotations, zoom and brightness changes.

The training script makes a seeded, stratified 80/10/10 image split. Similar images or images of the same leaf may occur across splits. This can inflate performance. A stronger study would group related images before splitting and evaluate on independent field photographs.

## Method

The baseline uses three convolutional layers and global average pooling. EfficientNet B0 starts with ImageNet weights and trains its classification head before unfreezing the feature extractor halfway through training. AdamW minimizes cross-entropy. The checkpoint with the best validation accuracy is retained.

The application loads the checkpoint and applies the same inference normalization. Grad-CAM uses gradients of the highest-scoring class with respect to the final convolutional features. The overlay shows influential regions and cannot establish the biological cause of symptoms.

## Evaluation

Run evaluate.py after training to compute test accuracy, per-class precision, recall and F1, plus macro and weighted averages. The script saves a confusion matrix and JSON report. The app displays elapsed inference time. Record latency on the deployment hardware and test upload usability with representative users.

## Demonstration results

The supplied archive has 15 outer class folders and a nested copy of the collection. The preparation script uses the outer folders. A demonstration selected up to 200 images per class with seed 42, giving 2,952 images. The split contained 2,361 training, 295 validation and 296 test images.

EfficientNet B0 trained for four epochs with a frozen feature extractor for the first two epochs. The best validation accuracy was 92.88 percent. Held-out test accuracy was 94.59 percent. Macro precision was 95.51 percent, recall 94.67 percent and F1 94.66 percent. These measurements describe the demonstration subset only. Related images can cross splits and the result needs independent field validation.

The checkpoint is in models/efficientnet.pt. The matching split manifest is beside it. Test metrics, the confusion matrix and a Grad-CAM example are in results/demo. To reproduce the subset, run make_demo_subset.py with the supplied ZIP and its default settings, then evaluate against that directory using the provided checkpoint. Training may vary across hardware.

## Interpretation and limitations

PlantVillage images often have controlled backgrounds. Field lighting, multiple symptoms, unfamiliar crops and unseen diseases can lead to incorrect predictions. The classifier always selects a known class. Seek local agricultural expertise before treatment. The application offers monitoring and verification guidance and avoids prescribing a specific pesticide.

## Proposed timeline

| Week | Milestone | Deadline |
| --- | --- | --- |
| 1 | Extract and inspect data, establish splits | End of week 1 |
| 2 | Train baseline and transfer model | End of week 2 |
| 3 | Evaluate models and review Grad-CAM examples | End of week 3 |
| 4 | Test app and deploy to chosen hosting service | End of week 4 |

## References

The dataset is available from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). Implementation uses [torchvision EfficientNet](https://pytorch.org/vision/stable/models/efficientnet.html) and [Streamlit](https://docs.streamlit.io/).
