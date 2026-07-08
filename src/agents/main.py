import asyncio
from functools import partial

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send

from src.agents.nodes import (
    plannerB_base_design,
    plannerB_base_design_eval,
    plannerB_base_design_format,
    plannerB_gap_filler_synthesizer,
    plannerB_gap_filler_worker,
    plannerB_gap_finder,
)
from src.agents.state_schemas import (
    PlannerBBaseDesignerState,
    PlannerBGapFillerWorkerState,
    PlannerBState,
)
from src.agents.tools import rag_search_tool, validate_design_dag, web_search_tavily, submit_verdict
from src.core.clients import _close_qdrant_client, get_deepseek_v4_flash

load_dotenv(override=True)

def get_context() -> str:
    return r"""
---Planner A Results---
## Core Contribution
The paper proposes the Transformer, a sequence transduction model that eschews recurrence entirely and relies solely on an attention mechanism—specifically, multi-headed self-attention—to draw global dependencies between input and output. This architecture allows for significantly more parallelization than recurrent or convolutional models, reaching new state-of-the-art BLEU scores on WMT 2014 English-to-German (28.4 BLEU) and English-to-French (41.8 BLEU) translation tasks.

## System Overview
The Transformer has an encoder-decoder architecture. The encoder maps an input sequence of symbol representations \((x_1, ..., x_n)\) to a sequence of continuous representations \(\mathbf{z} = (z_1, ..., z_n)\). The decoder then generates an output sequence \((y_1,...,y_m)\) one element at a time in an auto-regressive manner, consuming previously generated symbols as additional input when generating the next. Both encoder and decoder use stacked self-attention and point-wise, fully connected layers. The model processes the input by adding positional encodings to token embeddings, passing through the encoder stack, then through the decoder stack, which outputs probabilities for the next token via a learned linear transformation and softmax.

## Components

### Embedding Layer
Learned embeddings convert input tokens and output tokens to vectors of dimension \(d_{\text{model}}=512\). The same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation. In the embedding layers, those weights are multiplied by \(\sqrt{d_{\text{model}}}\).

### Positional Encoding
Positional encodings are added to the input embeddings at the bottom of both the encoder and decoder stacks. They have the same dimension \(d_{\text{model}}\) as the embeddings so they can be summed. The positional encoding for a given position \(pos\) and dimension index \(i\) is given by:
\[
\begin{aligned}
    PE_{(pos,2i)} &= \sin(pos / 10000^{2i/d_{\text{model}}}) \\
    PE_{(pos,2i+1)} &= \cos(pos / 10000^{2i/d_{\text{model}}})
\end{aligned}
\]

### Encoder Stack
The encoder is composed of a stack of \(N=6\) identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism. The second is a position-wise fully connected feed-forward network. A residual connection is employed around each of the two sub-layers, followed by layer normalization. The output of each sub-layer is \(\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))\). All sub-layers and embedding layers produce outputs of dimension \(d_{\text{model}}=512\). In a self-attention layer, all keys, values, and queries come from the same place—the output of the previous layer in the encoder—allowing each position in the encoder to attend to all positions in the previous layer.

### Decoder Stack
The decoder is also composed of a stack of \(N=6\) identical layers. In addition to the two sub-layers present in each encoder layer (multi-head self-attention and position-wise feed-forward), the decoder inserts a third sub-layer that performs multi-head attention over the output of the encoder stack. This is the "encoder-decoder attention" layer: queries come from the previous decoder layer, and keys and values come from the output of the encoder, allowing every position in the decoder to attend over all positions in the input sequence. Similar to the encoder, residual connections are employed around each of the sub-layers, followed by layer normalization. The self-attention sub-layer in the decoder stack is modified to prevent positions from attending to subsequent positions, preserving the auto-regressive property. This is done by masking out (setting to \(-\infty\)) all values in the input of the softmax that correspond to illegal connections.

### Position-wise Feed-Forward Networks
Each layer in both the encoder and decoder contains a fully connected feed-forward network applied to each position separately and identically. It consists of two linear transformations with a ReLU activation in between:
\[
\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2
\]
The linear transformations are the same across different positions but use different parameters from layer to layer. The dimensionality of input and output is \(d_{\text{model}}=512\), and the inner-layer dimensionality is \(d_{ff}=2048\).

### Scaled Dot-Product Attention
The attention function operates on a set of queries and keys of dimension \(d_k\) and values of dimension \(d_v\). The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key. In practice, the attention function is computed on a set of queries simultaneously, packed together into a matrix \(Q\). Keys and values are packed into matrices \(K\) and \(V\). The computation is:
\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

### Multi-Head Attention
Instead of performing a single attention function with \(d_{\text{model}}\)-dimensional keys, values, and queries, the model linearly projects the queries, keys, and values \(h\) times with different, learned linear projections to \(d_k\), \(d_k\), and \(d_v\) dimensions, respectively. On each projected version, the scaled dot-product attention function is performed in parallel, yielding \(d_v\)-dimensional output values. These are concatenated and once again projected to produce the final values:
\[
\begin{aligned}
    \mathrm{MultiHead}(Q, K, V) &= \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O\\
    \text{where}~\mathrm{head_i} &= \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
\end{aligned}
\]
The projections are parameter matrices \(W^Q_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}\) and \(W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}\). The model employs \(h=8\) parallel attention heads; for each, \(d_k=d_v=d_{\text{model}}/h=64\).

### Linear Transformation and Softmax (Output)
A learned linear transformation and softmax function convert the decoder output to predicted next-token probabilities. The weight matrix for this linear transformation is shared with the two embedding layers.

## Data Flow
1.  **Input Embedding:** Input tokens are converted to vectors of dimension \(d_{\text{model}}=512\) via a learned embedding layer, and the embedding weights are multiplied by \(\sqrt{d_{\text{model}}}\).
2.  **Positional Encoding Addition:** Sinusoidal positional encodings (dimension \(d_{\text{model}}\)) are added to the input embeddings.
3.  **Encoder Processing:** The result is passed through a stack of \(N=6\) identical encoder layers.
    - In each layer, the input first goes through multi-head self-attention.
    - A residual connection is applied (input added to output), followed by layer normalization.
    - The result is passed to a position-wise feed-forward network.
    - A second residual connection is applied (input added to output), followed by layer normalization.
    - The output of the final encoder layer is a sequence of continuous representations \(\mathbf{z} = (z_1, ..., z_n)\).
4.  **Output Embedding (shifted):** Output tokens are converted to vectors of dimension \(d_{\text{model}}=512\) via a learned embedding layer (weight matrix shared with input embedding and pre-softmax linear transformation), and the embedding weights are multiplied by \(\sqrt{d_{\text{model}}}\). The output embeddings are offset by one position.
5.  **Positional Encoding Addition:** Sinusoidal positional encodings are added to the output embeddings.
6.  **Decoder Processing (auto-regressive):** The result is passed through a stack of \(N=6\) identical decoder layers.
    - In each layer, the input first goes through masked multi-head self-attention (masking prevents attending to subsequent positions).
    - A residual connection is applied, followed by layer normalization.
    - The result (queries) and the encoder output (keys and values) are input to encoder-decoder multi-head attention.
    - A residual connection is applied, followed by layer normalization.
    - The result is passed to a position-wise feed-forward network.
    - A third residual connection is applied, followed by layer normalization.
7.  **Output Projection:** The decoder's final output is passed through a learned linear transformation (weight matrix shared with input and output embedding layers) and a softmax function to produce probabilities for the next token.

## Operation / Usage Procedure
At each step during generation, the model is auto-regressive, consuming the previously generated symbols as additional input when generating the next. The predictions for position \(i\) can depend only on the known outputs at positions less than \(i\). This is ensured by the masking in the decoder's self-attention, combined with the fact that the output embeddings are offset by one position.

## Key Equations
**Position-wise Feed-Forward Network:**
\[
\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2
\]
where \(W_1, b_1\) and \(W_2, b_2\) are parameters, and the ReLU activation \(\max(0, \cdot)\) is applied between the two linear transformations.

**Positional Encoding:**
\[
\begin{aligned}
    PE_{(pos,2i)} &= \sin(pos / 10000^{2i/d_{\text{model}}}) \\
    PE_{(pos,2i+1)} &= \cos(pos / 10000^{2i/d_{\text{model}}})
\end{aligned}
\]
where \(pos\) is the position, \(i\) is the dimension index, and \(d_{\text{model}}\) is the model dimension.

**Scaled Dot-Product Attention:**
\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]
where \(Q\) is the matrix of queries, \(K\) is the matrix of keys, \(V\) is the matrix of values, and \(d_k\) is the dimension of the keys and queries.

**Multi-Head Attention:**
\[
\begin{aligned}
    \mathrm{MultiHead}(Q, K, V) &= \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O \\
    \text{where}~\mathrm{head_i} &= \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
\end{aligned}
\]
where \(W^Q_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}\) and \(W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}\) are parameter matrices.

**Residual Connection and Layer Normalization:**
\(\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))\), where \(\mathrm{Sublayer}(x)\) is the function implemented by the sub-layer itself.

## Explicit Parameters
- `d_model = 512`: dimensionality of input, output, and all sub-layers in the model.
- `d_ff = 2048`: dimensionality of the inner layer of the position-wise feed-forward networks.
- `N = 6`: number of identical layers in both the encoder and decoder stacks.
- `h = 8`: number of parallel attention layers (heads) in multi-head attention.
- `d_k = 64`: dimension of queries and keys for each attention head, where `d_k = d_model / h`.
- `d_v = 64`: dimension of values for each attention head, where `d_v = d_model / h`.
- Embedding weights are multiplied by `sqrt(d_model)`.
"""

gap_filled_contex = r"""
---
## Core Contribution
The Transformer is a sequence transduction model that eschews recurrence entirely, relying instead on an attention mechanism to draw global dependencies between input and output. It allows significantly more parallelization than recurrent models and reaches a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

## System Overview
The Transformer follows an encoder-decoder architecture. The encoder maps an input sequence of symbol representations \((x_1, ..., x_n)\) to a sequence of continuous representations \(\mathbf{z} = (z_1, ..., z_n)\). The decoder then generates an output sequence \((y_1, ..., y_m)\) of symbols one element at a time, auto-regressively consuming previously generated symbols as additional input. Both encoder and decoder are composed of stacked self-attention and point-wise, fully connected layers. Input and output tokens are converted to \(d_{\text{model}}=512\)-dimensional vectors via learned embeddings, to which sinusoidal positional encodings are added. The encoder stack consists of \(N=6\) identical layers, each with a multi-head self-attention sub-layer and a position-wise feed-forward network, each followed by residual connection and layer normalization. The decoder stack also consists of \(N=6\) identical layers, with an additional multi-head attention sub-layer over the encoder output, and masking in the self-attention sub-layer to prevent attending to future positions. The final decoder output is passed through a learned linear transformation and softmax to produce next-token probabilities.

## Components

### Scaled Dot-Product Attention
The attention function maps a query and a set of key-value pairs to an output, computed as a weighted sum of the values, where the weight for each value is determined by a compatibility function of the query with the corresponding key. In Scaled Dot-Product Attention, the input consists of queries and keys of dimension \(d_k\) and values of dimension \(d_v\). The dot products of the query with all keys are computed, divided by \(\sqrt{d_k}\), and a softmax is applied to obtain the weights on the values. In practice, queries, keys, and values are packed into matrices \(Q\), \(K\), and \(V\) respectively, and the output matrix is computed as:

\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The scaling factor \(\frac{1}{\sqrt{d_k}}\) is used to counteract the effect of dot products growing large in magnitude for large values of \(d_k\), which would push the softmax into regions with extremely small gradients.

### Multi-Head Attention
Multi-Head Attention linearly projects the queries, keys, and values \(h\) times with different, learned linear projections to \(d_k\), \(d_k\), and \(d_v\) dimensions respectively. On each projected version, the attention function is performed in parallel, yielding \(d_v\)-dimensional output values. These are concatenated and once again projected, resulting in the final values. This allows the model to jointly attend to information from different representation subspaces at different positions. The operation is defined as:

\[
\begin{aligned}
\mathrm{MultiHead}(Q, K, V) &= \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O\\
\text{where}~\mathrm{head_i} &= \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
\end{aligned}
\]

The projections are parameter matrices \(W^Q_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}\), and \(W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}\). In this work, \(h=8\) parallel attention layers (heads) are used, with \(d_k = d_v = d_{\text{model}} / h = 64\). The Transformer uses multi-head attention in three ways: in encoder self-attention layers (keys, values, queries all from the previous encoder layer output), in decoder self-attention layers (masked to prevent attending to subsequent positions, preserving the auto-regressive property), and in encoder-decoder attention layers (queries from the previous decoder layer, keys and values from the encoder output).

### Position-wise Feed-Forward Networks
Each layer in the encoder and decoder contains a fully connected feed-forward network applied to each position separately and identically. It consists of two linear transformations with a ReLU activation in between:

\[
\mathrm{FFN}(x) = \max(0, xW_1 + b_1) W_2 + b_2
\]

The dimensionality of input and output is \(d_{\text{model}} = 512\), and the inner-layer has dimensionality \(d_{ff} = 2048\). While the linear transformations are the same across different positions, they use different parameters from layer to layer.

### Embeddings and Softmax
Learned embeddings convert input tokens and output tokens to vectors of dimension \(d_{\text{model}} = 512\). A learned linear transformation and softmax function convert the decoder output to predicted next-token probabilities. The same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation. In the embedding layers, these weights are multiplied by \(\sqrt{d_{\text{model}}}\).

### Positional Encoding
Positional encodings are added to the input embeddings at the bottoms of the encoder and decoder stacks to inject information about the order of the sequence. They have the same dimension \(d_{\text{model}}\) as the embeddings, so they can be summed. The positional encoding uses sine and cosine functions of different frequencies:

\[
\begin{aligned}
PE_{(pos,2i)} &= \sin(pos / 10000^{2i/d_{\text{model}}}) \\
PE_{(pos,2i+1)} &= \cos(pos / 10000^{2i/d_{\text{model}}})
\end{aligned}
\]

where \(pos\) is the position and \(i\) is the dimension. Each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from \(2\pi\) to \(10000 \cdot 2\pi\). This function was chosen because it may allow the model to extrapolate to sequence lengths longer than those encountered during training, as for any fixed offset \(k\), \(PE_{pos+k}\) can be represented as a linear function of \(PE_{pos}\). (Condition: The sinusoidal version is used; learned positional embeddings are an alternative, but the paper reports nearly identical results on the tasks tested.)

### Encoder and Decoder Stacks
The encoder is composed of a stack of \(N=6\) identical layers. Each layer has two sub-layers: a multi-head self-attention mechanism and a position-wise fully connected feed-forward network. A residual connection is employed around each sub-layer, followed by layer normalization: the output of each sub-layer is \(\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))\). All sub-layers and embeddings produce outputs of dimension \(d_{\text{model}} = 512\).

The decoder is also composed of a stack of \(N=6\) identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Residual connections and layer normalization are used around each sub-layer. The self-attention sub-layer in the decoder stack is modified to prevent positions from attending to subsequent positions. This masking is implemented inside scaled dot-product attention by setting (masking out) to \(-\infty\) all values in the input of the softmax that correspond to illegal connections. This masking, combined with the fact that the output embeddings are offset by one position, ensures that predictions for position \(i\) can depend only on the known outputs at positions less than \(i\). (Condition: The auto-regressive property requires that the decoder output for position \(i\) uses only outputs at positions \(< i\).)

## Data Flow
1. **Input and Output Embedding**: Input tokens (source sequence) are converted to vectors of dimension \(d_{\text{model}} = 512\) via learned embeddings, multiplied by \(\sqrt{d_{\text{model}}}\). Output tokens (target sequence, shifted right by one position) are similarly embedded (shared weight matrix).
2. **Positional Encoding**: Sinusoidal positional encodings (same dimension \(d_{\text{model}}\)) are added to both the source and target embeddings.
3. **Encoder Stack**: The embedded source sequence (with positional encoding) passes through \(N=6\) identical encoder layers. Each layer: (a) multi-head self-attention (queries, keys, values all from the previous layer output) → residual connection + layer normalization → (b) position-wise feed-forward network → residual connection + layer normalization. The output of the final encoder layer is the sequence of continuous representations \(\mathbf{z}\).
4. **Decoder Stack**: The embedded target sequence (with positional encoding, shifted right) passes through \(N=6\) identical decoder layers. Each layer: (a) masked multi-head self-attention (with masking to prevent attending to future positions) → residual connection + layer normalization → (b) multi-head attention over the encoder output (queries from the previous decoder layer, keys and values from the encoder output) → residual connection + layer normalization → (c) position-wise feed-forward network → residual connection + layer normalization. The output of the final decoder layer is a sequence of vectors.
5. **Output Projection**: The decoder output is passed through a learned linear transformation (shared weight with embedding layers) and softmax to yield predicted next-token probabilities.

## Operation / Usage Procedure
The model is auto-regressive: at each step, the decoder generates an output symbol one element at a time, consuming the previously generated symbols as additional input when generating the next. The masking in the decoder self-attention ensures that predictions for position \(i\) can depend only on the known outputs at positions less than \(i\). The specific procedure for selection, search, or sampling (e.g., beam search, greedy decoding) is not specified in the provided text.

## Key Equations
- **Scaled Dot-Product Attention**:
    \(\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V\)
    where \(Q\), \(K\), \(V\) are matrices of queries, keys, and values, and \(d_k\) is the dimension of keys.
- **Multi-Head Attention**:
    \(\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O\)
    where \(\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)\)
    with projections \(W^Q_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}\), \(W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}\).
- **Position-wise Feed-Forward Network**:
    \(\mathrm{FFN}(x) = \max(0, xW_1 + b_1) W_2 + b_2\)
- **Positional Encoding**:
    \(PE_{(pos,2i)} = \sin(pos / 10000^{2i/d_{\text{model}}})\)
    \(PE_{(pos,2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})\)
    where \(pos\) is the position and \(i\) is the dimension.
- **Residual Connection with Layer Normalization**:
    Output of each sub-layer = \(\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))\)

## Explicit Parameters
- \(N = 6\): number of identical layers in both encoder and decoder stacks.
- \(d_{\text{model}} = 512\): dimensionality of input embeddings, positional encodings, and all sub-layer outputs.
- \(d_{ff} = 2048\): inner-layer dimensionality of the position-wise feed-forward network.
- \(h = 8\): number of parallel attention heads in multi-head attention.
- \(d_k = d_v = 64\): dimension of keys, queries, and values per head (given by \(d_{\text{model}} / h\)).
- \(\sqrt{d_{\text{model}}}\) used as multiplicative factor for embedding weights.
- \(\frac{1}{\sqrt{d_k}}\) used as scaling factor in scaled dot-product attention.

## Recovered System Constants & Parameters

- **Dropout Rate (Pdrop):** 0.1 (base model)
- **Dropout Application Location:**
  - Output of each sub-layer before residual addition and layer normalization
  - Sums of embeddings and positional encodings in both encoder and decoder stacks
- **Layer Normalization Epsilon (ε):** 1e−5 (from Ba et al., 2016; confirmed by standard reference implementations)
- **Layer Normalization Learnable Scale (γ):** 1D tensor, size = d_model = 512, initialized to 1
- **Layer Normalization Learnable Bias (β):** 1D tensor, size = d_model = 512, initialized to 0
- **Attention Mask (Decoder Masked Self-Attention):**
  - Matrix M ∈ ℝ^(n×n), strictly upper triangular
  - Values: 0 on and below diagonal (allowed), -∞ above diagonal (illegal)
  - Operation: M added to QK^T / √d_k before softmax

## Recovered Structural & Component Mechanics

- **Weight Tying:** Same weight matrix shared between embedding layers and pre-softmax linear transformation. Pre-softmax linear layer uses transpose of shared embedding weight matrix. Embedding weights multiplied by sqrt(d_model) before use (after Press and Wolf, 2016).
- **Positional Encoding Generation:** Positions computed on-the-fly for current input sequence length. Sinusoidal encoding formula allows direct computation for any integer pos, enabling extrapolation to longer sequences without precomputation or preset range.

## Undocumented Components / Implementation Leeway

- **Decoding Procedure (Inference):** Standard decoding strategy (beam search, greedy decoding, or other search method) is not specified in the original paper. The paper states the model is auto-regressive and generates output "one element at a time," but leaves search strategy entirely to the practitioner. Downstream planner should select appropriate inference-time decoding method based on task requirements.
"""

# def get_base_design() -> str:
#     return r"""
# ## Paper Summary
# The Transformer is a sequence transduction model that replaces recurrence with stacked self‑attention and position‑wise feed‑forward networks. It follows an encoder‑decoder architecture where both stacks consist of \(N=6\) identical layers; each encoder layer has multi‑head self‑attention and a feed‑forward network, and each decoder layer adds a third encoder‑decoder attention sub‑layer. The model uses sinusoidal positional encodings, shared embedding/softmax weights, and residual connections with layer normalization, achieving state‑of‑the‑art translation quality with significantly more parallelism than recurrent models.

# ## Shared Conventions
# - **Hyperparameters** (fixed for all tasks):
#   - \(d_{\text{model}} = 512\)
#   - \(d_{ff} = 2048\)
#   - \(h = 8\)
#   - \(d_k = d_v = 64\)
#   - \(N = 6\)
#   - Embedding scaling factor: \(\sqrt{d_{\text{model}}}\)
#   - Attention scaling factor: \(1 / \sqrt{d_k}\)
# - **Weight sharing**:
#   - A single weight matrix \(\mathbf{W}_{\text{embed}} \in \mathbb{R}^{V \times d_{\text{model}}}\) (where \(V\) is vocabulary size) is used for the source embedding, target embedding, and the pre‑softmax linear transformation (the latter uses the same matrix transposed: \(\mathbf{W}_{\text{embed}}^\mathsf{T}\)).
# - **Tensor layout**: All sequence‑aware tensors use batch‑first shape: `(batch_size, seq_len, d_model)` unless noted otherwise.
# - **Activation**: ReLU in position‑wise feed‑forward networks.
# - **Normalisation**: LayerNorm (standard mean/variance normalisation with learnable affine parameters) applied as \(\text{LayerNorm}(x + \text{Sublayer}(x))\).
# - **Positional encoding**: Sinusoidal, computed as described in the paper; encoding matrix shape `(max_seq_len, d_model)`.
# - **Token handling**: Standard special tokens are assumed: `<pad>` (id 0), `<bos>` (id 1), `<eos>` (id 2). Padding is used in batched sequences; causal masking in the decoder prevents attention to future positions.

# ## Assumptions Requiring Verification
# 1. **Maximum sequence length** – The paper does not specify a maximum length for positional encodings. We assume a configurable `max_seq_len = 512` for training; inference may extrapolate to longer sequences using the sinusoidal formula.
#    *Rationale*: Needed to produce a fixed‑size encoding table; 512 is a common default for translation tasks.
#    *Affected tasks*: `positional_encoding`, `embedding_layer`, `encoder_layer`, `decoder_layer`, `transformer_model`.

# 2. **Greedy decoding for inference** – The top‑level generation task uses greedy decoding (argmax at each step) rather than beam search.
#    *Rationale*: The paper does not prescribe a specific decoding algorithm; greedy is the simplest default.
#    *Affected tasks*: `transformer_model`.

# 3. **Layer normalisation formula** – The paper does not detail LayerNorm; we assume the standard implementation (mean/variance with affine transform).
#    *Rationale*: Common practice in modern Transformer implementations; without this assumption the sub‑layer residual behaviour is underspecified.
#    *Affected tasks*: `encoder_layer`, `decoder_layer`.

# 4. **Vocabulary and tokenisation** – The design assumes a fixed, known vocabulary size \(V\) and the existence of `<pad>`, `<bos>`, `<eos>` tokens.
#    *Rationale*: Required for embedding and output projection tasks; the paper does not define these, but they are necessary for any concrete implementation.
#    *Affected tasks*: `embedding_layer`, `output_projection`, `transformer_model`.

# 5. **Training vs inference mode** – The design below focuses on the **inference** (auto‑regressive generation) system. All sub‑tasks are shared with training; training can use the same components with teacher forcing (no generation loop).
#    *Rationale*: The paper’s “Usage Procedure” describes auto‑regressive generation. A separate training pipeline is out of scope for this design but can be built from the same tasks.
#    *Affected tasks*: `transformer_model`.

# ## Global I/O Contract
# **Input**
# - Source token IDs: integer tensor of shape `(batch_size, src_len)`.
# - Start token ID (scalar, e.g. `<bos>`) – used only during inference.
# - (Optional for training – not part of this design) Target token IDs: integer tensor of shape `(batch_size, tgt_len)`.

# **Output**
# - Generated token IDs: integer tensor of shape `(batch_size, max_output_len)` produced one token at a time in auto‑regressive fashion.
# - (For a forward pass without generation) Logits/probabilities are not a top‑level output; the system as designed here ends with token IDs. The sub‑task `output_projection` can be used to obtain probabilities when needed.

# ## Task List

# ### Task 1
# - **Name**: `scaled_dot_product_attention`
# - **Description**: Computes the standard scaled dot‑product attention: \( \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V \). Optionally accepts an additive mask (set to \(-\infty\) before softmax) to prevent attention to certain positions.
# - **Paper reference**: Section 3.2.1, Equation (1)
# - **Inputs**:
#   - `Q`: Tensor `(batch, seq_len_q, d_k)` – queries.
#   - `K`: Tensor `(batch, seq_len_k, d_k)` – keys.
#   - `V`: Tensor `(batch, seq_len_k, d_v)` – values.
#   - `mask`: Optional tensor `(batch, seq_len_q, seq_len_k)` with `–inf` for masked positions.
# - **Outputs**:
#   - `attention_output`: Tensor `(batch, seq_len_q, d_v)` – weighted sum of values.
#   - `attention_weights`: Tensor `(batch, seq_len_q, seq_len_k)` – softmax weights (useful for analysis, not required for forward pass).
# - **Reads from shared conventions**: `d_k`, `d_v`, attention scaling factor \(1/\sqrt{d_k}\).
# - **Depends on**: none
# - **Check condition**: For a given Q, K, V with valid shapes, output has shape `(batch, q_len, d_v)`. The attention weights sum to 1 along the key dimension (within floating error). With a causal mask, positions \(j > i\) receive weight 0.
# - **Open questions**: none
# - **Notes for task writer**: Implement using batched matrix multiplication. Ensure numerical stability when masking.

# ### Task 2
# - **Name**: `multi_head_attention`
# - **Description**: Projects Q, K, V \(h\) times with learned linear projections, applies `scaled_dot_product_attention` per head, concatenates results, and applies a final output projection.
# - **Paper reference**: Section 3.2.2, Equations (2)–(3)
# - **Inputs**:
#   - `Q`: Tensor `(batch, seq_len_q, d_model)`
#   - `K`: Tensor `(batch, seq_len_k, d_model)`
#   - `V`: Tensor `(batch, seq_len_k, d_model)`
#   - `mask`: Optional mask tensor (broadcastable to `(batch, h, seq_len_q, seq_len_k)` or `(batch, seq_len_q, seq_len_k)`)
#   - `W_Q`, `W_K`, `W_V`: Per‑head projection matrices – either as a single tensor of shape `(h, d_model, d_k)` each or as `(d_model, h*d_k)` etc. (implementation choice).
#   - `W_O`: Output projection matrix – shape `(h*d_v, d_model)`.
# - **Outputs**:
#   - `output`: Tensor `(batch, seq_len_q, d_model)` – result of multi‑head attention.
# - **Reads from shared conventions**: `d_model`, `h`, `d_k`, `d_v`.
# - **Depends on**: `scaled_dot_product_attention`
# - **Check condition**: With \(h=1\) and identity projections, output equals `scaled_dot_product_attention(Q, K, V)`. Output shape is `(batch, q_len, d_model)`. Changing number of heads preserves output shape.
# - **Open questions**: none
# - **Notes for task writer**: The mask may need to be expanded from `(batch, q_len, k_len)` to `(batch, h, q_len, k_len)`. Handle the per‑head split and concatenation.

# ### Task 3
# - **Name**: `position_wise_feed_forward`
# - **Description**: Applies two linear transformations with a ReLU activation in between, identically to each position in the sequence.
# - **Paper reference**: Section 3.3, Equation (4)
# - **Inputs**:
#   - `x`: Tensor `(batch, seq_len, d_model)`
#   - `W1`: Weight matrix `(d_model, d_ff)`
#   - `b1`: Bias vector `(d_ff,)`
#   - `W2`: Weight matrix `(d_ff, d_model)`
#   - `b2`: Bias vector `(d_model,)`
# - **Outputs**:
#   - `output`: Tensor `(batch, seq_len, d_model)`
# - **Reads from shared conventions**: `d_model`, `d_ff`.
# - **Depends on**: none
# - **Check condition**: For input `x`, output shape is `(batch, seq_len, d_model)`. If \(x\) is zeros, output equals \(b_2\) (with ReLU(\(b_1\)) applied first). The transformation is applied independently per position.
# - **Open questions**: none
# - **Notes for task writer**: No weight sharing between layers; each call receives its own parameters.

# ### Task 4
# - **Name**: `positional_encoding`
# - **Description**: Generates the sinusoidal positional encoding matrix for positions up to `max_len`. Output can be added to token embeddings at the encoder and decoder inputs.
# - **Paper reference**: Section 3.5, Equations (5)–(6)
# - **Inputs**:
#   - `max_len`: integer – maximum sequence length to pre‑compute.
# - **Outputs**:
#   - `pe`: Tensor `(max_len, d_model)` – positional encodings.
# - **Reads from shared conventions**: `d_model`.
# - **Depends on**: none
# - **Check condition**: For all `pos < max_len` and dimension `i`, `pe[pos, i]` matches the sinusoidal formula (within floating error). Wavelengths form a geometric progression from \(2\pi\) to \(10000 \cdot 2\pi\).
# - **Open questions**: none
# - **Notes for task writer**: Compute once and cache. The encoding is additive, so shape matches embedding output.

# ### Task 5
# - **Name**: `embedding_layer`
# - **Description**: Maps token IDs to \(d_{\text{model}}\)-dimensional vectors using a learned embedding matrix, then multiplies by \(\sqrt{d_{\text{model}}}\).
# - **Paper reference**: Section 3.4 (Embeddings and Softmax)
# - **Inputs**:
#   - `token_ids`: integer tensor `(batch, seq_len)` – token indices.
#   - `embed_weight`: weight matrix `(vocab_size, d_model)` – shared with `output_projection`.
# - **Outputs**:
#   - `embeddings`: Tensor `(batch, seq_len, d_model)` – scaled embeddings.
# - **Reads from shared conventions**: `d_model`, embedding scaling factor \(\sqrt{d_{\text{model}}}\).
# - **Depends on**: none
# - **Check condition**: For input token IDs of shape `(batch, seq_len)`, output shape is `(batch, seq_len, d_model)`. The same token ID at different batch positions produces identical vectors. Output is the embedding times \(\sqrt{d_{\text{model}}}\).
# - **Open questions**: none
# - **Notes for task writer**: The weight matrix is shared with the output projection (see Shared Conventions). Use a `nn.Embedding`‑like lookup.

# ### Task 6
# - **Name**: `output_projection`
# - **Description**: Applies a learned linear transformation (using the shared embedding weight transposed) to the decoder output, then a softmax to produce next‑token probabilities.
# - **Paper reference**: Section 3.4 (Embeddings and Softmax)
# - **Inputs**:
#   - `decoder_output`: Tensor `(batch, seq_len, d_model)`
#   - `embed_weight`: weight matrix `(vocab_size, d_model)` – shared with `embedding_layer` (used as \(\mathbf{W}_{\text{embed}}^\mathsf{T}\)).
# - **Outputs**:
#   - `log_probs`: Tensor `(batch, seq_len, vocab_size)` – log‑softmax (or probabilities) for each position.
# - **Reads from shared conventions**: weight sharing (matrix is used transposed).
# - **Depends on**: none (but shares parameters with `embedding_layer`)
# - **Check condition**: Output shape `(batch, seq_len, vocab_size)`. Probabilities sum to 1 along the vocab dimension. The linear weight is exactly \(\mathbf{W}_{\text{embed}}^\mathsf{T}\) (the same matrix used in `embedding_layer`).
# - **Open questions**: Should the task output logits (for training) or probabilities (for inference)? We produce log‑probabilities (log softmax) to support both; user can convert if needed.
# - **Notes for task writer**: The linear transformation has no bias. The weight transpose may be performed implicitly.

# ### Task 7
# - **Name**: `encoder_layer`
# - **Description**: A single encoder layer consisting of: (a) multi‑head self‑attention (Q, K, V from the same input) → residual + LayerNorm, (b) position‑wise feed‑forward → residual + LayerNorm.
# - **Paper reference**: Section 3.1, Figures 1–2
# - **Inputs**:
#   - `x`: Tensor `(batch, seq_len, d_model)`
#   - `self_attn_params`: Parameters for `multi_head_attention` (projection matrices).
#   - `ff_params`: Parameters for `position_wise_feed_forward`.
#   - `ln1_params`, `ln2_params`: LayerNorm affine parameters for the two sub‑layers.
# - **Outputs**:
#   - `output`: Tensor `(batch, seq_len, d_model)`
# - **Reads from shared conventions**: `d_model`, LayerNorm convention (standard); uses `multi_head_attention` and `position_wise_feed_forward` as subroutines.
# - **Depends on**: `multi_head_attention`, `position_wise_feed_forward`
# - **Check condition**: Output shape matches input shape. With dropout disabled and suitable initialisation, output is close to input (residual connections dominate). The self‑attention uses mask = None (full bidirectional attention).
# - **Open questions**: none
# - **Notes for task writer**: LayerNorm is applied after adding the residual. Use the paper’s formulation: \(\text{LayerNorm}(x + \text{Sublayer}(x))\).

# ### Task 8
# - **Name**: `decoder_layer`
# - **Description**: A single decoder layer: (a) masked multi‑head self‑attention → residual + LayerNorm, (b) multi‑head attention over encoder output (queries from decoder, keys/values from encoder) → residual + LayerNorm, (c) position‑wise feed‑forward → residual + LayerNorm.
# - **Paper reference**: Section 3.1, Figures 1–2
# - **Inputs**:
#   - `x`: Tensor `(batch, tgt_len, d_model)` – decoder input.
#   - `encoder_output`: Tensor `(batch, src_len, d_model)`
#   - `self_attn_params`: Parameters for multi‑head self‑attention.
#   - `cross_attn_params`: Parameters for encoder‑decoder attention.
#   - `ff_params`: Parameters for feed‑forward.
#   - `ln1_params`, `ln2_params`, `ln3_params`: LayerNorm parameters.
#   - `self_attn_mask`: Causal mask for self‑attention (prevent attending to future positions).
# - **Outputs**:
#   - `output`: Tensor `(batch, tgt_len, d_model)`
# - **Reads from shared conventions**: `d_model`, LayerNorm; subroutine conventions.
# - **Depends on**: `multi_head_attention`, `position_wise_feed_forward`
# - **Check condition**: Output shape matches input `x` shape. With causal mask, position \(i\) in the output does not depend on positions \(j > i\) in the input `x`. Cross‑attention uses no mask (encoder sequence is fully visible).
# - **Open questions**: none
# - **Notes for task writer**: The causal mask should be generated inside this task or passed; ensure appropriate broadcasting. The encoder‑decoder attention uses `Q` from decoder, `K` and `V` from encoder.

# ### Task 9
# - **Name**: `encoder_stack`
# - **Description**: Stacks \(N=6\) identical `encoder_layer`s. The output of one layer is the input to the next. The final layer’s output is the encoder representation \(\mathbf{z}\).
# - **Paper reference**: Section 3.1, “Encoder”
# - **Inputs**:
#   - `x`: Tensor `(batch, src_len, d_model)` – source embeddings with positional encodings added.
#   - `layer_params_list`: List of length \(N\), each element contains the parameters for one `encoder_layer` (attention, feed‑forward, layer norms).
# - **Outputs**:
#   - `encoder_output`: Tensor `(batch, src_len, d_model)`
# - **Reads from shared conventions**: \(N = 6\), `d_model`.
# - **Depends on**: `encoder_layer`
# - **Check condition**: Output shape is `(batch, src_len, d_model)`. For \(N=0\) (trivial stack), output equals input. When all layers are identity (pass‑through parameters), output ≈ input + residual contributions.
# - **Open questions**: none
# - **Notes for task writer**: Apply layers sequentially. Each layer has independent parameters.

# ### Task 10
# - **Name**: `decoder_stack`
# - **Description**: Stacks \(N=6\) identical `decoder_layer`s, feeding the encoder output into each layer’s cross‑attention. The final layer’s output is used to produce token probabilities.
# - **Paper reference**: Section 3.1, “Decoder”
# - **Inputs**:
#   - `x`: Tensor `(batch, tgt_len, d_model)` – target embeddings (with positional encodings added and auto‑regressive shift).
#   - `encoder_output`: Tensor `(batch, src_len, d_model)`
#   - `layer_params_list`: List of length \(N\), each element contains the parameters for one `decoder_layer`.
#   - `self_attn_causal_mask`: causal mask for the entire stack (same mask for all layers, based on `tgt_len`).
# - **Outputs**:
#   - `decoder_output`: Tensor `(batch, tgt_len, d_model)`
# - **Reads from shared conventions**: \(N = 6\), `d_model`.
# - **Depends on**: `decoder_layer` (also implicitly on `encoder_stack` because `encoder_output` comes from it, but the dependency is data‑flow only, not a task dependency; `decoder_stack` does not call `encoder_stack` directly).
# - **Check condition**: Output shape is `(batch, tgt_len, d_model)`. For a trivial decoder (single layer with identity attention), output ≈ input. The final output can be used by `output_projection`.
# - **Open questions**: none
# - **Notes for task writer**: The causal mask is computed once for the given `tgt_len` and reused per layer. The encoder output does not change during the autoregressive generation; cache it.

# ### Task 11
# - **Name**: `transformer_model`
# - **Description**: Full inference‑mode Transformer. Applies source embedding + positional encoding → `encoder_stack` → then runs an autoregressive loop: for each new token, embed the current target prefix, add positional encoding, run `decoder_stack` with the cached encoder output, apply `output_projection`, and sample (greedy argmax) the next token. Stops when `<eos>` is produced or a maximum generation length is reached.
# - **Paper reference**: Data flow, Section 3.1; auto‑regressive description.
# - **Inputs**:
#   - `source_ids`: Integer tensor `(batch, src_len)` – source token IDs.
#   - `start_token_id`: Integer – `<bos>` token ID.
#   - `max_gen_len`: Integer – maximum number of tokens to generate.
#   - `model_params`: Collection of all parameters (embedding weight, source & target positional encoding, encoder & decoder stack parameters, output projection weight).
# - **Outputs**:
#   - `output_ids`: Integer tensor `(batch, actual_gen_len)` – generated token IDs (padded to `max_gen_len` or truncated at `<eos>`).
# - **Reads from shared conventions**: All hyperparameters, weight sharing convention, tensor shapes.
# - **Depends on**: `embedding_layer`, `positional_encoding`, `encoder_stack`, `decoder_stack`, `output_projection`
# - **Check condition**: Output shape `(batch, <= max_gen_len)`. The output tokens form a plausible sequence (identity‑preserving: if `source_ids` contains a known translation pattern, output should match). The decoder self‑attention mask prevents future token leakage. The generation loop correctly caches encoder output.
# - **Open questions**:
#   - Should the task handle batching with variable‑length source sequences? (Assume padding with `<pad>` and a corresponding encoder‑attention mask.)
#   - What is the exact termination condition? We assume stopping at `<eos>` for each sequence independently.
#   - Is teacher‑forced forward (training) a separate task? (Yes; we leave it out of this design.)
# - **Notes for task writer**: Use a while loop over `max_gen_len` steps. At each step, `decoder_stack` receives the entire generated prefix (not just the last token) because the decoder uses full self‑attention with a causal mask. The encoder output is computed once and cached. Pad the output batch to the same length; handle `<eos>` termination per batch element.

# ## Task Update Log
# (none yet)
# """

def get_base_design():
    return r"""
## Paper Summary
The Transformer is a sequence transduction model that relies entirely on multi-headed self-attention, discarding recurrence. It uses an encoder-decoder architecture with stacked layers of attention and position-wise feed-forward networks, augmented with residual connections and layer normalization. The model achieves state-of-the-art BLEU scores on WMT 2014 English-German and English-French translation by replacing recurrence with parallelizable attention.

## Shared Conventions
- `d_model = 512` — input/output dimensionality and sub-layer output size.
- `d_ff = 2048` — inner dimensionality of position-wise feed-forward networks.
- `N = 6` — number of identical layers in the encoder and decoder stacks.
- `h = 8` — number of attention heads.
- `d_k = d_v = 64` — per-head query/key and value dimensionality; derived as `d_model / h`.
- `embed_scale = sqrt(d_model) = sqrt(512)` — multiplicative factor applied to embedding lookups (but not to the output linear projection).
- `vocab_size` — size of the shared vocabulary; treated as an external hyperparameter provided to the model. The embedding weight matrix has shape `[vocab_size, d_model]`.
- Residual connection pattern: after every sub-layer, `LayerNorm(x + Sublayer(x))`.
- Decoder self-attention mask: future positions are masked by adding `-inf` to the pre-softmax logits.

## Assumptions Requiring Verification
- The output linear transformation (pre-softmax) has no bias term; it uses the transpose of the shared embedding weight matrix. Reason: the paper says “learned linear transformation” without mentioning bias and shares weights with embeddings. Affects `token_embedding_and_projection` and `output_projection`.
- All linear projections inside multi-head attention (`W^Q_i, W^K_i, W^V_i, W^O`) have no bias terms. Reason: the equations do not include biases, and the original Transformer implementation typically omits them. Affects `multi_head_attention`.
- Source and target vocabularies are identical; weight sharing between input embeddings, output embeddings, and output projection assumes a single vocabulary. Affects `token_embedding_and_projection` and `transformer_forward`.
- The model does not apply dropout to embedding sums or sub-layer outputs. Reason: the extraction does not mention dropout as an explicit parameter or operation. Affects `encoder_layer`, `decoder_layer`, `encoder`, `decoder`.

## Global I/O Contract
- Input:
    - `source_tokens`: integer tensor of shape `[batch_size, src_len]` — token indices of the source sequence.
    - `target_tokens`: integer tensor of shape `[batch_size, tgt_len]` — token indices of the target sequence, shifted right by one position (i.e., first token is start-of-sequence).
- Output:
    - `probabilities`: float tensor of shape `[batch_size, tgt_len, vocab_size]` — next-token probabilities where each row sums to 1 (softmax over the vocabulary).
- Additional hyperparameter: `vocab_size` (shared vocabulary size) must be supplied to the model.

## Task List

### Task: positional_encoding
- Name: positional_encoding
- Description: Generates sinusoidal positional encodings according to the formula in Section 3.5. Produces a matrix of shape `[max_length, d_model]` where even dimensions use sine and odd dimensions use cosine, with frequencies determined by position and the constant 10000.
- Paper reference: Section 3.5, “Positional Encoding”; Eq. for `PE_(pos,2i)` and `PE_(pos,2i+1)`.
- Inputs:
    - `max_length` (int) — the maximum sequence length to encode.
- Outputs:
    - `pos_encoding` (tensor) — shape `[max_length, d_model]`, dtype float.
- Reads from shared conventions: `d_model`
- Depends on: none
- Check condition: For `max_length=2`, check that `pos_encoding[0,0]` ≈ 0 (sin 0), `pos_encoding[0,1]` ≈ 1 (cos 0), and `pos_encoding[1,0]` ≈ sin(1). Numerical values must match the closed-form sine/cosine computation within a reasonable tolerance.
- Open questions: none
- Notes for task writer: The encoding is meant to be added to token embeddings; no learnable parameters.

### Task: layer_normalization
- Name: layer_normalization
- Description: Implements layer normalization over the last dimension (`d_model`) as used after every residual sub-layer. Contains learnable scaling and bias parameters of shape `d_model`.
- Paper reference: Section 5.1, mentions “layer normalization” after residual connections.
- Inputs:
    - `x` (tensor) — shape `[..., d_model]`, the input to normalize.
- Outputs:
    - `normalized_x` (tensor) — same shape as `x`, with statistics computed across the `d_model` dimension.
- Reads from shared conventions: `d_model`
- Depends on: none
- Check condition: For an input of ones, after normalization (scale=1, bias=0) the output should be all zeros (up to epsilon). For an input with unit variance and zero mean along the last dimension, the output should equal the input when scale=1, bias=0.
- Open questions: The exact epsilon value is not specified; a typical default (e.g., 1e-5) is acceptable.
- Notes for task writer: The module must maintain its own scale and bias parameters (trainable).

### Task: feed_forward_network
- Name: feed_forward_network
- Description: Implements the position-wise feed-forward network `FFN(x) = max(0, xW1 + b1) W2 + b2`, applied independently to each position. Takes the input tensor and the layer-specific weight matrices/bias vectors, and returns the transformed tensor.
- Paper reference: Section 3.3, “Position-wise Feed-Forward Networks”; Eq. `FFN(x) = max(0, xW1 + b1) W2 + b2`.
- Inputs:
    - `x` (tensor) — shape `[batch, seq, d_model]`
    - `W1` (tensor) — shape `[d_model, d_ff]`
    - `b1` (tensor) — shape `[d_ff]`
    - `W2` (tensor) — shape `[d_ff, d_model]`
    - `b2` (tensor) — shape `[d_model]`
- Outputs:
    - `output` (tensor) — shape `[batch, seq, d_model]`
- Reads from shared conventions: `d_model`, `d_ff`
- Depends on: none
- Check condition: With `W1` and `W2` set to zeros, the output should equal `b2` for every position. With `W1` identity-like (first `d_ff` columns of identity), `b1=0`, `W2` identity-like (first `d_model` rows of identity), `b2=0`, ReLU should pass positive half; verify shape and non-negativity.
- Open questions: none
- Notes for task writer: This is a stateless function; the caller supplies the parameters.

### Task: multi_head_attention
- Name: multi_head_attention
- Description: Implements multi-head scaled dot-product attention. Given queries (Q), keys (K), values (V), linearly projects them `h` times to `d_k`, `d_k`, `d_v`, computes `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V` per head, concatenates heads, and projects with `W^O`. Supports an optional additive mask (for decoder self-attention).
- Paper reference: Section 3.2, “Multi-Head Attention”; Eqs. for Attention and MultiHead.
- Inputs:
    - `Q` (tensor) — shape `[batch, seq_q, d_model]`
    - `K` (tensor) — shape `[batch, seq_kv, d_model]`
    - `V` (tensor) — shape `[batch, seq_kv, d_model]`
    - `mask` (tensor, optional) — shape `[batch, seq_q, seq_kv]`, with `-inf` at positions to mask, `0` elsewhere
    - `W_Q` list of `h` tensors — each shape `[d_model, d_k]`
    - `W_K` list of `h` tensors — each shape `[d_model, d_k]`
    - `W_V` list of `h` tensors — each shape `[d_model, d_v]`
    - `W_O` (tensor) — shape `[h * d_v, d_model]`
- Outputs:
    - `attn_output` (tensor) — shape `[batch, seq_q, d_model]`
- Reads from shared conventions: `h`, `d_model`, `d_k`, `d_v`, and the scaling factor `sqrt(d_k)` inside attention.
- Depends on: none
- Check condition: With all projection weights set to zero and `W_O` zero, output should be all zeros. With identity-like weights (appropriate padding) and no mask, the output should match a manual scaled dot-product attention computation for a small synthetic example. With a mask containing `-inf` at position (i,j), the softmax weight at (i,j) must be 0.
- Open questions: Are biases included in the projection layers? Per Assumptions, we assume no biases. Task writer should follow this.
- Notes for task writer: The attention softmax is applied row-wise over the last dimension; the mask is added before softmax.

### Task: token_embedding_and_projection
- Name: token_embedding_and_projection
- Description: Creates and manages the shared weight matrix of shape `[vocab_size, d_model]` used for input embeddings, output embeddings, and the output linear projection. Provides two operations: `embed_tokens` (lookup scaled by `sqrt(d_model)`) and `linear_project` (unscaled linear transformation to logits using the same weight matrix transposed, no bias).
- Paper reference: Section 3.4 “Embeddings and Softmax” (weight sharing), Section 3.1 “Input and Output Embeddings” (scaling).
- Inputs:
    - `vocab_size` (int) — number of tokens in the shared vocabulary.
- Outputs:
    - `embed_tokens` (callable) — function signature `(token_indices: [batch, seq]) -> embeddings: [batch, seq, d_model]`; multiplies looked-up weights by `sqrt(d_model)`.
    - `linear_project` (callable) — function signature `(hidden: [batch, seq, d_model]) -> logits: [batch, seq, vocab_size]`; computes `hidden @ W.T` with the shared weight matrix `W` and no bias.
    - `weight` (tensor) — shape `[vocab_size, d_model]`, the shared embedding/projection matrix (exposed for weight tying checks).
- Reads from shared conventions: `d_model`, `vocab_size` (hyperparameter), `embed_scale` (`sqrt(d_model)`)
- Depends on: none
- Check condition: (1) For a given token index, `embed_tokens` returns `weight[index] * sqrt(d_model)`. (2) `linear_project` applied to a one-hot vector (or the weight row itself) yields logits where the highest value corresponds to the correct token.
- Open questions: Weight initialization strategy is not specified; task writer may use a standard scheme (e.g., Xavier uniform). Not an ambiguity affecting design.
- Notes for task writer: Ensure that both `embed_tokens` and `linear_project` share the exact same weight tensor object.

### Task: encoder_layer
- Name: encoder_layer
- Description: Constructs a single encoder layer: multi-head self-attention (Q, K, V are the same input) followed by residual connection and layer normalization, then a position-wise feed-forward network followed by residual connection and layer normalization.
- Paper reference: Section 3.1 “Encoder Layer”, Figure 1 left.
- Inputs:
    - `multi_head_attention_fn` — the callable from `multi_head_attention`
    - `feed_forward_fn` — the callable from `feed_forward_network`
    - `layer_norm_fn` — the callable from `layer_normalization`
    - (implicit) The task defines the layer structure; the actual layer parameters will be supplied when the layer is instantiated later.
- Outputs:
    - `encoder_layer_fn` (callable) — signature `(x: [batch, seq, d_model], parameters) -> output: [batch, seq, d_model]`, where `parameters` is a collection containing the attention projection matrices, FFN weights, and layer norm parameters for this layer.
- Reads from shared conventions: `d_model`, residual pattern `LayerNorm(x + Sublayer(x))`
- Depends on: multi_head_attention, feed_forward_network, layer_normalization
- Check condition: Using dummy parameters where attention acts as identity (W_O set so that concatenation recovers input) and FFN is identity (e.g., W2 zero, b2 zero after appropriate settings), the output of the layer should equal the input (residual path). Verify shape preservation.
- Open questions: none
- Notes for task writer: Self-attention uses no mask; the same `x` is passed as Q, K, V.

### Task: decoder_layer
- Name: decoder_layer
- Description: Constructs a single decoder layer: masked multi-head self-attention, residual+layernorm; multi-head encoder-decoder attention (Q from decoder, K,V from encoder output), residual+layernorm; position-wise FFN, residual+layernorm.
- Paper reference: Section 3.1 “Decoder Layer”, Figure 1 right.
- Inputs:
    - `multi_head_attention_fn`
    - `feed_forward_fn`
    - `layer_norm_fn`
    - (implicit) layer structure; parameters supplied on instantiation.
- Outputs:
    - `decoder_layer_fn` (callable) — signature `(x: [batch, tgt_len, d_model], encoder_output: [batch, src_len, d_model], mask: [batch, tgt_len, tgt_len], parameters) -> output: [batch, tgt_len, d_model]`.
- Reads from shared conventions: `d_model`, residual pattern
- Depends on: multi_head_attention, feed_forward_network, layer_normalization
- Check condition: With identity weights and a fully zero mask, output approximates input (residual). With future masking (upper triangle `-inf`), a position’s output must not depend on future positions; test by perturbing future input and verifying no change.
- Open questions: none
- Notes for task writer: The self-attention mask is provided from outside (the decoder assembler); the encoder-decoder attention receives no mask.

### Task: encoder
- Name: encoder
- Description: Implements the full encoder stack. Takes source token indices, embeds them (with scaling), adds positional encodings, and passes the result through `N=6` encoder layers (each with independent parameters), outputting the encoded sequence `z`.
- Paper reference: Section 3.1 “Encoder”, Figure 1 left stack.
- Inputs:
    - `source_tokens` (tensor) — `[batch, src_len]`
    - `embed_tokens` — callable from `token_embedding_and_projection`
    - `pos_encoding` — tensor from `positional_encoding` (covering up to `src_len`)
    - `encoder_layer_fn` — callable from `encoder_layer`
    - `parameters` — collection of parameters for all 6 layers and layer norms.
- Outputs:
    - `z` (tensor) — `[batch, src_len, d_model]`, the encoder output.
- Reads from shared conventions: `N=6`, `d_model`, `embed_scale`
- Depends on: token_embedding_and_projection, positional_encoding, encoder_layer
- Check condition: For identity-like layers (as per `encoder_layer` check), the output should equal the scaled embeddings plus positional encodings. Output shape must be `[batch, src_len, d_model]`.
- Open questions: none
- Notes for task writer: Instantiate 6 layers with independent parameter sets; apply sequentially.

### Task: decoder
- Name: decoder
- Description: Implements the full decoder stack. Takes target token indices (shifted right), embeds them (scaled), adds positional encodings, builds an upper-triangular self-attention mask, and passes through `N=6` decoder layers (each receiving encoder output `z`). Returns decoder hidden states.
- Paper reference: Section 3.1 “Decoder”, Figure 1 right stack.
- Inputs:
    - `target_tokens` (tensor) — `[batch, tgt_len]`
    - `encoder_output` (tensor) — `[batch, src_len, d_model]`
    - `embed_tokens` — from `token_embedding_and_projection`
    - `pos_encoding` — from `positional_encoding` (must cover `tgt_len`)
    - `decoder_layer_fn` — from `decoder_layer`
    - `parameters` — all decoder layers’ parameters.
- Outputs:
    - `decoder_hidden` (tensor) — `[batch, tgt_len, d_model]`
- Reads from shared conventions: `N=6`, `d_model`, `embed_scale`
- Depends on: token_embedding_and_projection, positional_encoding, decoder_layer
- Check condition: With identity layers and all-zero mask, output equals embedding+positional encoding. With upper-triangular `-inf` mask, a perturbation in a future position must not affect the current position’s output. Shape `[batch, tgt_len, d_model]`.
- Open questions: none
- Notes for task writer: Build the mask as a square matrix of size `tgt_len` with `0` in lower triangle (including diagonal) and `-inf` in upper triangle, broadcast to batch.

### Task: output_projection
- Name: output_projection
- Description: Applies the final linear transformation and softmax to produce next-token probabilities. Uses the shared embedding weight matrix (via `linear_project`) without scaling, then softmax.
- Paper reference: Section 3.4 “Embeddings and Softmax” (output transformation).
- Inputs:
    - `decoder_hidden` (tensor) — `[batch, tgt_len, d_model]`
    - `linear_project` — callable from `token_embedding_and_projection`
- Outputs:
    - `probabilities` (tensor) — `[batch, tgt_len, vocab_size]`, values sum to 1 along last dimension.
- Reads from shared conventions: `vocab_size`
- Depends on: token_embedding_and_projection
- Check condition: For a dummy decoder output, `probabilities.sum(axis=-1)` must be all ones. If `decoder_hidden` is exactly a row of the embedding weight matrix, the corresponding token should receive the highest probability.
- Open questions: none
- Notes for task writer: Softmax is applied along the `vocab_size` dimension.

### Task: transformer_forward
- Name: transformer_forward
- Description: The full Transformer forward pass. Accepts source and target token sequences, encodes, decodes, and projects to token probabilities, wiring together all subcomponents.
- Paper reference: Overall architecture (Figure 1).
- Inputs:
    - `source_tokens` — `[batch, src_len]`
    - `target_tokens` — `[batch, tgt_len]`
    - All subcomponent callables: `encoder` (callable), `decoder` (callable), `output_projection` (callable), plus their parameters.
- Outputs:
    - `probabilities` — `[batch, tgt_len, vocab_size]`
- Reads from shared conventions: none directly
- Depends on: encoder, decoder, output_projection
- Check condition: End-to-end shape check: output shape is `[batch, tgt_len, vocab_size]`; probabilities sum to 1. For a minimal random model with fixed seed, output should be reproducible given the same inputs.
- Open questions: none
- Notes for task writer: This task composes the model; it does not implement any new layers.

## Task Update Log
(none yet)
"""


def dispatch_gap_filler_workers(state: PlannerBState):
    if not state.gap_list:
        return "PlannerB_gap_filler_synthesizer"

    send_commands = []
    for gap in state.gap_list[:10]: # NOTE: We set a hard limit of 10 gaps to avoid too many workers
        send_commands.append(
            Send(
                "PlannerB_gap_filler_worker_subgraph",
                PlannerBGapFillerWorkerState(
                    paper_arxiv_id=state.paper_arxiv_id,
                    context=state.base_context,
                    gap=gap,
                # {
                #     'paper_arxiv_id': state.paper_arxiv_id,
                #     'context': state.base_context,
                #     'gap': gap,
                # }
                )
            )
        )
    return send_commands


async def plannerB_gap_filler():
    # ------------- worker subgraph -------------
    worker_builder = StateGraph(state_schema=PlannerBGapFillerWorkerState)
    worker_builder.add_node("worker", plannerB_gap_filler_worker)
    tools = [web_search_tavily]
    worker_builder.add_node("tools", ToolNode(tools=tools))

    worker_builder.add_edge(START, "worker")
    worker_builder.add_conditional_edges(
        "worker",
        tools_condition,
        path_map={
            "tools": "tools",
            "__end__": END,
        },
    )
    worker_builder.add_edge("tools", "worker")

    gap_filler_subgraph = worker_builder.compile()

    # ------------- main graph -------------
    graph_builder = StateGraph(state_schema=PlannerBState)

    # add nodes
    graph_builder.add_node('PlannerB_gap_finder', plannerB_gap_finder)
    graph_builder.add_node("PlannerB_gap_filler_worker_subgraph", gap_filler_subgraph)
    graph_builder.add_node("PlannerB_gap_filler_synthesizer", plannerB_gap_filler_synthesizer)

    # add edge
    graph_builder.add_edge(START, "PlannerB_gap_finder")
    graph_builder.add_conditional_edges(
        "PlannerB_gap_finder",
        dispatch_gap_filler_workers,  # returns list[Send("PlannerB_gap_filler_worker", {...})] or routes straight to synthesizer
        path_map=["PlannerB_gap_filler_synthesizer", "PlannerB_gap_filler_worker_subgraph"],
    )
    graph_builder.add_edge("PlannerB_gap_filler_worker_subgraph", "PlannerB_gap_filler_synthesizer")
    graph_builder.add_edge("PlannerB_gap_filler_synthesizer", END)

    # buidling graph
    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")

    paper_arxiv_id = '1706.03762'
    plannerB_state = {
        'paper_arxiv_id': paper_arxiv_id,
        'base_context': get_context(),
    }

    result = await graph.ainvoke(plannerB_state)
    print(result['base_context'])


# -------------------- Designer --------------------

def base_design_eval_route(state: PlannerBBaseDesignerState, messages_key: str = "eval_message_history"):
    if isinstance(state, list):
        ai_message = state[-1]
    elif (isinstance(state, dict) and (messages := state.get(messages_key, []))) or (messages := getattr(state, messages_key, [])):
        ai_message = messages[-1]
    else:
        msg = f"No messages found in input state to tool_edge: {state}"
        raise ValueError(msg)

    if (
        hasattr(ai_message, "tool_calls")
        and len(ai_message.tool_calls) > 0
        and (not any(tc.get("name") == "submit_verdict" for tc in ai_message.tool_calls))
    ):
        return "tools"
    if state.base_design_eval_pass:
        return "base_designer_formatter"
    else:
        return "base_designer"

def base_design_route(state: PlannerBBaseDesignerState):
    if state.is_final_round:
        return "base_designer_formatter"
    else:
        return "base_designer_eval"

async def plannerB_design():
    graph_builder = StateGraph(state_schema=PlannerBBaseDesignerState)
    tools = [web_search_tavily, rag_search_tool, validate_design_dag, submit_verdict] # ! Make sure this tool list matches the tool list used in the nodes

    graph_builder.add_node('base_designer', plannerB_base_design)
    graph_builder.add_node('base_designer_eval', plannerB_base_design_eval)
    graph_builder.add_node("tools", ToolNode(tools=tools, messages_key='eval_message_history'))
    graph_builder.add_node('base_designer_formatter', plannerB_base_design_format)

    graph_builder.add_edge(START, 'base_designer')
    graph_builder.add_conditional_edges(
        'base_designer',
        base_design_route,
        {
            'base_designer_formatter': 'base_designer_formatter',
            'base_designer_eval': 'base_designer_eval',
        }
    )
    graph_builder.add_conditional_edges(
        'base_designer_eval',
        base_design_eval_route,
        {
            'tools': 'tools',
            'base_designer': 'base_designer',
            'base_designer_formatter': 'base_designer_formatter',
        }
    )
    graph_builder.add_edge("tools", "base_designer_eval")
    # graph_builder.add_conditional_edges('base_designer_eval', base_design_eval_revise_condition, {'base_designer': })
    graph_builder.add_edge('base_designer_formatter', END)


    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")

    paper_arxiv_id = '1706.03762'
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_context(),
    )

    result = await graph.ainvoke(state)
    print(result)



# ------ Strcutred output formatter

async def test():
    from src.agents.nodes import plannerB_base_design_format

    paper_arxiv_id = '1706.03762'
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_context(),
        base_design=get_base_design(),
    )

    formatted_design = await plannerB_base_design_format(state)
    print(formatted_design)



if __name__ == "__main__":

    _close_qdrant_client() # Run once immediately to ensure no lingering client
    # asyncio.run(plannerB_design())

    asyncio.run(test())
