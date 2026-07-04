from src.agents.state_schemas import PlannerBState, PlannerBGapFillerWorkerState
from src.agents.nodes import plannerB_gap_filler_worker, plannerB_gap_filler_synthesizer, plannerB_gap_finder
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
from langgraph.types import Send
import asyncio

from src.agents.tools import web_search_tavily
load_dotenv(override=True)

def get_context() -> str:
    return r"""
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
                    context=state.plannerA_context,
                    gap=gap,
                # {
                #     'paper_arxiv_id': state.paper_arxiv_id,
                #     'context': state.plannerA_context,
                #     'gap': gap,
                # }
                )
            )
        )
    return send_commands


async def main():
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
        'plannerA_context': get_context(),
    }

    result = await graph.ainvoke(plannerB_state)
    print(result['plannerA_context'])


if __name__ == "__main__":
    asyncio.run(main())
