import asyncio
from functools import partial
import json
import logging

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send

from src.agents.nodes import (
    plannerB_base_design,
    plannerB_base_design_eval,
    plannerB_base_design_format,
    plannerB_base_design_format,
    plannerB_gap_filler_synthesizer,
    plannerB_gap_filler_worker,
    plannerB_gap_finder,
    plannerB_task_writer,
)
from src.agents.state_schemas import (
    PlannerBBaseDesignerState,
    PlannerBGapFillerWorkerState,
    PlannerBState,
    PlannerBTaskWriterState,
)
from src.agents.tools import (
    rag_search_tool,
    submit_verdict,
    validate_design_dag,
    web_search_tavily,
)
from src.agents.utils import extract_interface_section
from src.core.clients import _close_qdrant_client
from src.core.logger import get_logger

load_dotenv(override=True)
base_logger = get_logger(__name__)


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

async def base_design_structured_output_formatter():
    import json

    paper_arxiv_id = '1706.03762'
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_context(),
        base_design=get_base_design(),
    )

    design = await plannerB_base_design_format(state)

    formatted_design = design["formatted_design"]
    with open("formatted_design.json", "w") as f:
        json.dump(formatted_design, f, indent=4)


    print(design)

# ------ Task Writer

def dispatch_task_writer_workers(state: PlannerBBaseDesignerState):
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher"})
    if state.task_group_level >= len(state.execution_waves):
        logger.info(f"route to END")
        return "__end__"
    
    logger.info(f"Dispatching tasks level {state.task_group_level}")

    current_level_tasks_name = state.execution_waves[state.task_group_level] # get the tasks for current level
    formatted_design = state.formatted_design
    tasks: dict = formatted_design['tasks']
    send_commands = []
    for task_name in current_level_tasks_name:
        task = tasks[task_name]

        shared_task_context = "## Paper Summary:\n" + formatted_design['paper_summary'] + '\n\n'
        shared_task_context += "## Shared Conventions:\n" + formatted_design['shared_conventions'] + '\n\n'
        shared_task_context += "## Paper Gloabal I/O:\n" + formatted_design['global_io_contract'] + '\n\n'
        shared_task_context += "## Paper Assumptions:\n" + '\n'.join([assumption.get('text', "") for assumption in formatted_design['assumptions']]) + '\n\n'

        dependencies = ""
        for dp in task['depends_on']:
            dep_name = formatted_design['tasks'][dp]['name']
            dependencies += "## " + dep_name + '\n'
            dependencies += ('Task Description:\n' + formatted_design['tasks'][dp]['description']) + '\n'
            dependencies += ('Task Outputs:\n' + formatted_design['tasks'][dp]['outputs']) + '\n'

            # this part is taken from the detailed task written in the previous parallel run. (thats why we run the tasks in an order from DAG)
            detailed_dependent_task = state.tasks_detailed_spec[dp]
            interface_section = extract_interface_section(detailed_dependent_task, task_name=dep_name)
            if interface_section:
                dependencies += ('\n\nTask Interface (as implemented):\n' + interface_section) + '\n\n'
            else:
                dependencies += '\n'

        task_writer_state = PlannerBTaskWriterState(
            paper_arxiv_id=state.paper_arxiv_id,
            task=task,
            shared_task_context=shared_task_context,
            dependency_interfaces=dependencies,
        )

        send_commands.append(Send("PlannerB_task_writer_subgraph", task_writer_state))

    if not send_commands: 
        raise RuntimeError(f"⛔️ No tasks found!") 
    return send_commands


def _dispatcher_node(state: PlannerBBaseDesignerState):
    """
    It just helps with routing to the task writer subgraph or the end
    """
    logger = logging.LoggerAdapter(base_logger, extra={"arxiv_id": state.paper_arxiv_id, "role": "dispatcher node"})
    logger.info("_dispatcher_node")
    return{'task_group_level': state.task_group_level+1}


async def detailed_task_writer():

    # ------ task writer subgraph ------
    subgraph_builder = StateGraph(PlannerBTaskWriterState)
    subgraph_builder.add_node('task_writer', plannerB_task_writer)
    subgraph_builder.add_edge(START, 'task_writer')
    subgraph_builder.add_edge('task_writer', END)
    task_writer_subgraph = subgraph_builder.compile()

    # ------ main graph ------
    graph_builder = StateGraph(PlannerBBaseDesignerState)
    graph_builder.add_node('PlannerB_task_writer_subgraph', task_writer_subgraph)
    graph_builder.add_node("dispatcher", _dispatcher_node)

    graph_builder.add_edge(START, "dispatcher")
    graph_builder.add_conditional_edges(
        'dispatcher',
        dispatch_task_writer_workers,
        [END, 'PlannerB_task_writer_subgraph']
    )
    graph_builder.add_edge('PlannerB_task_writer_subgraph', 'dispatcher')

    graph = graph_builder.compile()

    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        with open("graph_structure.png", "wb") as f:
            f.write(png_bytes)
        print("Graph successfully saved to graph_structure.png!")
    except Exception as e:
        print(f"Could not generate PNG: {e}")


    paper_arxiv_id = '1706.03762'
    # should come from the previous step, but we load it for now.
    with open('.saved_content/formatted_design.json', 'r') as f:
        formatted_design = json.load(f)
    state = PlannerBBaseDesignerState(
        paper_arxiv_id=paper_arxiv_id,
        base_context=get_context(),
        base_design=get_base_design(),
        formatted_design=formatted_design,
        design_dag_metadata={'positional_encoding': [], 'layer_normalization': [], 'feed_forward_network': [], 'multi_head_attention': [], 'token_embedding_and_projection': [], 'encoder_layer': ['multi_head_attention', 'feed_forward_network', 'layer_normalization'], 'decoder_layer': ['multi_head_attention', 'feed_forward_network', 'layer_normalization'], 'encoder': ['token_embedding_and_projection', 'positional_encoding', 'encoder_layer'], 'decoder': ['token_embedding_and_projection', 'positional_encoding', 'decoder_layer'], 'output_projection': ['token_embedding_and_projection'], 'transformer_forward': ['encoder', 'decoder', 'output_projection']},
        execution_waves=[['positional_encoding', 'layer_normalization', 'feed_forward_network', 'multi_head_attention', 'token_embedding_and_projection'], ['encoder_layer', 'decoder_layer', 'output_projection'], ['encoder', 'decoder'], ['transformer_forward']],
    )

    response = await graph.ainvoke(state)

    # saving all detailed tasks in file
    tasks_detailed_spec = response.get("tasks_detailed_spec", {})

    with open(".saved_content/task_details.md", "w", encoding="utf-8") as file:
        file.write("# Detailed Task Specifications\n\n")
        for task_name, spec in tasks_detailed_spec.items():
            file.write(f"# Task: {task_name}\n")
            file.write("=" * 80 + "\n")
            file.write(spec)
            file.write("\n\n" + "=" * 80 + "\n\n")

    # saving as JSON to access each task individually
    with open(".saved_content/task_details.json", "w", encoding="utf-8") as file:
        json.dump(tasks_detailed_spec, file, indent=4)

    print("Saved all detailed task specs to task_details.md and task_details.json")

    return response

if __name__ == "__main__":

    _close_qdrant_client() # Run once immediately to ensure no lingering client
    asyncio.run(detailed_task_writer())