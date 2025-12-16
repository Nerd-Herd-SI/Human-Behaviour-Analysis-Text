# Emotion Classification Model - Deployment Package

## Model Information
- **Model Name**: RoBERTa-based Emotion Classifier (Improved)
- **Base Model**: roberta-base
- **Number of Emotions**: 28
- **Optimal Threshold**: 0.8000

## Performance Summary
- **Micro F1-Score**: 0.2745
- **Macro F1-Score**: 0.2588
- **Micro Recall**: 0.3103
- **Hamming Loss**: 0.0705

## Files Included
1. `emotion_classifier_improved.keras` - Trained neural network model
2. `model_config.json` - Model configuration and metadata
3. `class_weights.pkl` - Class weights used during training
4. `per_emotion_metrics.csv` - Detailed performance metrics per emotion
5. `deployment_guide.md` - This file

## Deployment Requirements
```bash
pip install transformers==4.x.x
pip install tensorflow==2.x.x
pip install torch
pip install numpy pandas
```

## Quick Start - Load and Use Model

```python
import tensorflow as tf
import json
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

# Load configuration
with open('models/model_config.json', 'r') as f:
    config = json.load(f)

# Load model
model = tf.keras.models.load_model('models/emotion_classifier_improved.keras')

# Load RoBERTa for embeddings
tokenizer = AutoTokenizer.from_pretrained('roberta-base')
roberta = AutoModel.from_pretrained('roberta-base')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
roberta = roberta.to(device)
roberta.eval()

# Function to predict
def predict(text, threshold=0.8000):
    # Tokenize
    inputs = tokenizer([text], padding=True, truncation=True, 
                      max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Get embeddings
    with torch.no_grad():
        outputs = roberta(**inputs)
    
    # Mean pooling
    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = (token_embeddings * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    embedding = (summed / counts).cpu().numpy()
    
    # Predict
    probs = model.predict(embedding, verbose=0)[0]
    predictions = (probs > threshold).astype(int)
    
    # Map to emotion names
    emotions = config['emotion_names']
    return {emotions[i]: float(probs[i]) for i in range(len(emotions)) if predictions[i] == 1}

# Example usage
result = predict("I'm so happy today!")
print(result)
```

## Emotions Detected
admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral

## Model Architecture
- Input: 768-dim RoBERTa embeddings (frozen)
- Layer 1: 1024 neurons, ReLU, BatchNorm, Dropout(0.4)
- Layer 2: 512 neurons, ReLU, BatchNorm, Dropout(0.4)
- Layer 3: 256 neurons, ReLU, BatchNorm, Dropout(0.3)
- Output: 28 neurons, Sigmoid

## Training Details
- Optimizer: Adam (lr=0.001)
- Loss: Weighted Binary Crossentropy
- Early Stopping: patience=5
- Learning Rate Reduction: factor=0.5, patience=3
- Total Epochs Trained: 30

## Notes
- This model uses frozen RoBERTa embeddings, so you'll need to extract embeddings first
- The optimal threshold was determined using validation set to maximize F1 score
- Class weights were used during training to handle imbalanced emotions
