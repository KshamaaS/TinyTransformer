# Tiny Transformer for Shakespeare Text Generation

**Author**: Kshamaa Suresh 
**Course**: Applied Machine Learning (Columbia University)  
**Date**: Fall 2024  

## Overview

This project implements a **Tiny Transformer** architecture from scratch using PyTorch for next-token prediction on Shakespeare's complete works. The model learns to generate coherent Shakespeare-style text by predicting the next token given a sequence of previous tokens.

## Project Highlights

- ✅ Built complete Transformer architecture with multi-head self-attention
- ✅ Implemented WordPiece tokenization (vocabulary size: 500)
- ✅ Achieved **validation perplexity of 45.25** (11x better than random guessing)
- ✅ Trained on 1.1M characters of Shakespeare text
- ✅ Generated coherent Shakespeare-style text samples
- ✅ Visualized attention patterns across heads and layers

## Model Architecture

### Specifications
- **Model Type**: Decoder-only Transformer (GPT-style)
- **Hidden Dimension (d_model)**: 128
- **Number of Layers**: 3
- **Attention Heads**: 8
- **Sequence Length**: 64 tokens
- **Vocabulary Size**: 500 (WordPiece tokens)
- **Total Parameters**: 722,676

### Components
1. **Token Embeddings**: Maps tokens to 128-dimensional vectors
2. **Positional Embeddings**: Adds position information to input
3. **Multi-Head Self-Attention**: 8 parallel attention mechanisms per layer
4. **Feed-Forward Networks**: 2-layer MLP with ReLU activation
5. **Layer Normalization**: Applied before attention and FFN
6. **Residual Connections**: Skip connections around each sub-layer

## Dataset

- **Source**: Tiny Shakespeare dataset (Complete works of Shakespeare)
- **Size**: 1,115,394 characters
- **Unique Characters**: 65
- **Train/Validation Split**: 90/10
- **Tokenization**: WordPiece with 500 vocabulary size
- **Compression Ratio**: ~2.7x (tokens vs characters)

## Training Details

### Optimization
- **Optimizer**: AdamW (weight_decay=0.01)
- **Learning Rate Schedule**: 
  - Warmup: Linear from 0 to 3e-4 (500 steps)
  - Decay: Cosine annealing to 1e-5
- **Batch Size**: 64
- **Epochs**: 20
- **Hardware**: Google Colab GPU (T4)

### Loss & Metrics
- **Loss Function**: Cross-Entropy Loss
- **Evaluation Metric**: Perplexity (PPL)
- **Best Validation PPL**: 45.25
- **Final Validation Loss**: 3.8123

## Results

### Performance Metrics
```
Model: Tiny Transformer
  • Hidden size (d_model): 128
  • Number of layers: 3
  • Number of heads: 8
  • Total parameters: 722,676
Validation Loss: 3.8123
Validation Perplexity (PPL): 45.25

Interpretation:
  • Lower perplexity = better predictions
  • Random guessing would give PPL ≈ 500
  • Your model is 11.0x better than random!
```

### Sample Generated Text

**Seed**: "To be or not to be"
```
To be or not to bed , ' tis . A curse and person . Have you forgot you , 
go become you all : Let me come to know acccuse . CORIOLANUS : Well , let 
them he stand about the way to lament it . Go , I ' ll do it not . 
HERMIONE : It cannot discover my mind .
```

**Seed**: "The king"
```
The king was fall since and the seas of mine . Dorset , with all behold , 
as your ears of York ! WARWICK : Ah , that , to give gentle sovereign ; 
not how torment myself and nothing York . YORK : How far suppose , not 
your father ? DUKE OF YORK : O , my dear lord
```

## Key Features

### 1. WordPiece Tokenization
- Trained custom tokenizer on Shakespeare corpus
- Vocabulary size: 500 tokens
- Special tokens: `[UNK]`, `[PAD]`
- Efficient subword tokenization

### 2. Attention Visualization
- Averaged attention patterns across all heads
- Layer-wise attention heatmaps
- Insight into what the model learns to attend to

### 3. Text Generation
- Temperature-based sampling (temperature=0.8)
- Configurable max length
- Clean WordPiece marker removal in output

## Project Structure

```
.
├── AML_Assignment3.ipynb          # Main notebook
├── README.md                      # This file
├── best_tiny_transformer.pt       # Saved model weights
├── shakespeare_wordpiece_tokenizer.json  # Trained tokenizer
├── training_curves.png            # Loss and perplexity plots
├── average_attention_patterns.png # Attention visualizations
└── requirements.txt               # Python dependencies
```

## Installation & Usage

### Prerequisites
```bash
pip install torch torchvision
pip install tokenizers
pip install numpy pandas matplotlib seaborn
pip install requests
```

### Running the Notebook
1. Open `AML_Assignment3.ipynb` in Google Colab or Jupyter
2. Ensure GPU runtime is enabled (for Colab: Runtime → Change runtime type → GPU)
3. Run all cells sequentially

### Generating Text
```python
from generate import generate_text_clean

# Load model and tokenizer
model.load_state_dict(torch.load('best_tiny_transformer.pt'))
tokenizer = Tokenizer.from_file('shakespeare_wordpiece_tokenizer.json')

# Generate text
text = generate_text_clean(
    model=model,
    tokenizer=tokenizer,
    seed_text="To be or not to be",
    max_length=200,
    temperature=0.8,
    device='cuda'
)
print(text)
```

## Implementation Details

### Multi-Head Attention
```python
class MultiHeadAttention(nn.Module):
    - Splits d_model into num_heads
    - Parallel attention computations
    - Scaled dot-product attention
    - Causal masking for autoregressive generation
```

### Transformer Block
```python
class TransformerBlock(nn.Module):
    - Layer norm → Multi-head attention → Residual
    - Layer norm → Feed-forward → Residual
    - Dropout for regularization
```

### Positional Encoding
- Learned positional embeddings
- Added to token embeddings
- Maximum sequence length: 64 tokens

## Learning Outcomes

Through this project, I gained hands-on experience with:
- ✅ Implementing Transformer architecture from scratch
- ✅ Understanding self-attention mechanisms
- ✅ Training language models on GPU
- ✅ Tokenization strategies (WordPiece)
- ✅ Learning rate scheduling (warmup + cosine decay)
- ✅ Perplexity as an evaluation metric
- ✅ Text generation with temperature sampling

## Future Improvements

- Increase model size (more layers, larger d_model)
- Implement beam search for generation
- Add top-k and nucleus sampling
- Fine-tune on specific Shakespeare plays
- Experiment with different tokenization strategies
- Add gradient clipping for stability
- Implement mixed precision training

## Acknowledgments

- **Dataset**: Andrej Karpathy's Tiny Shakespeare dataset
- **Course**: Applied Machine Learning, Columbia University
- **Framework**: PyTorch, HuggingFace Tokenizers

## License

This project is for educational purposes as part of coursework at Columbia University.

---

**Contact**: ks4423@columbia.edu
**GitHub**: https://github.com/KshamaaS
