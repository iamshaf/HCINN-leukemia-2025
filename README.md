# Hybrid Involution CNN for Blood Cell Classification

A deep learning model combining involution layers and convolutional neural networks for accurate classification of blood cell types. This hybrid architecture achieves 98% accuracy on blood cell image classification.

## Overview

This project implements a Hybrid Involution Convolutional Neural Network (HICNN) for classifying four types of white blood cells:
- **Eosinophil** (Class 0)
- **Lymphocyte** (Class 1)
- **Monocyte** (Class 2)
- **Neutrophil** (Class 3)

The model combines the spatial-specific capabilities of involution operations with traditional convolution to capture both local and global patterns in blood cell images.

## Key Features

- **Hybrid Architecture**: Combines involution and convolution layers for enhanced feature extraction
- **High Accuracy**: Achieves 98% validation accuracy
- **Comprehensive Evaluation**: Includes confusion matrix, ROC curves, calibration curves, and Brier score analysis
- **GPU Accelerated**: Optimized for GPU training with gradient accumulation
- **Visualization Tools**: Built-in functions for training history and model performance visualization

## Architecture

The model consists of:
1. Initial convolutional layer (7x7, stride 2)
2. Three hybrid involution-convolution blocks with increasing channel dimensions (128, 256, 512)
3. Adaptive average pooling
4. Fully connected layer for classification

### Involution Layer
The involution layer generates spatially-specific kernels, allowing the model to adapt to different regions of the input image more effectively than standard convolution.

## Requirements

```
torch>=1.9.0
torchvision>=0.10.0
tensorflow>=2.6.0
keras>=2.6.0
numpy>=1.19.5
pandas>=1.3.0
scikit-learn>=0.24.2
matplotlib>=3.4.2
seaborn>=0.11.1
opencv-python>=4.5.3
tqdm>=4.62.0
```

## Installation

```bash
git clone https://github.com/yourusername/HICNN-Leukemia.git
cd HICNN-Leukemia
pip install -r requirements.txt
```

## Dataset

The model uses the Blood Cells dataset with the following structure:
```
dataset2-master/
└── images/
    └── TRAIN/
        ├── EOSINOPHIL/
        ├── LYMPHOCYTE/
        ├── MONOCYTE/
        └── NEUTROPHIL/
```

Dataset available at: [Kaggle Blood Cells Dataset](https://www.kaggle.com/datasets/paultimothymooney/blood-cells)

## Usage

### Training

```python
# Load data and create model
train_loader, val_loader = get_data_loaders(batch_size=16)
model = HybridInvolutionCNN(num_classes=4)

# Initialize trainer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
trainer = Trainer(model, criterion, optimizer, device, gradient_accumulation_steps=4)

# Train model
for epoch in range(50):
    train_loss, train_acc = trainer.train_epoch(train_loader)
    val_loss, val_acc = trainer.validate(val_loader)
```

### Evaluation

```python
# Plot training history
plot_training_history()

# Generate confusion matrix
plot_confusion_matrix(cm, class_names)

# Plot ROC curves
plot_roc_curve()

# Plot calibration curve
plot_calibration_curve_enhanced()

# Calculate Brier score
calculate_brier_score_enhanced()
```

## Results

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | 98% |
| **Precision (avg)** | 0.98 |
| **Recall (avg)** | 0.98 |
| **F1-Score (avg)** | 0.98 |

### Class-wise Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Eosinophil | 0.99 | 0.95 | 0.97 |
| Lymphocyte | 1.00 | 0.99 | 0.99 |
| Monocyte | 1.00 | 1.00 | 1.00 |
| Neutrophil | 0.95 | 1.00 | 0.97 |

### Model Characteristics
- **Overall Brier Score**: 0.0069 (indicating excellent calibration)
- **Training Time**: ~37 minutes for 50 epochs
- **Parameters**: Optimized with gradient accumulation for memory efficiency

## Visualization Examples

The notebook includes comprehensive visualization tools:
- Training/Validation loss and accuracy curves
- Confusion matrix with enhanced styling
- Multi-class ROC curves with AUC scores
- Probability distribution plots
- Calibration curves with Expected Calibration Error (ECE)

## Model Hyperparameters

- **Input Size**: 128x128x3
- **Batch Size**: 16
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Epochs**: 50
- **Gradient Accumulation Steps**: 4

## Project Structure

```
HICNN-Leukemia/
├── HICNN-Leukemia.ipynb    # Main notebook with model and training
├── best_model.pth           # Saved model weights
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{hicnn_leukemia,
  title={Hybrid Involution CNN for Blood Cell Classification},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/yourusername/HICNN-Leukemia}}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Dataset provided by Paul Mooney on Kaggle
- Involution layer implementation inspired by "Involution: Inverting the Inherence of Convolution for Visual Recognition" (Li et al., 2021)

## Contact

For questions or collaboration opportunities, please open an issue or contact [your.email@example.com]

## Future Work

- [ ] Implement data augmentation for improved generalization
- [ ] Experiment with different involution configurations
- [ ] Add support for real-time inference
- [ ] Extend to additional blood cell types
- [ ] Deploy as web application for clinical use
