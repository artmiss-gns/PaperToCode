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
---Planner A Results---

## Core Contribution
The Transformer is a model architecture that eschews recurrence entirely and relies solely on an attention mechanism to draw global dependencies between input and output. It is the first sequence transduction model based entirely on attention, replacing recurrent layers with multi-headed self-attention. This allows for significantly more parallelization and achieves state-of-the-art translation quality in significantly less training time.

## System Overview
The Transformer follows a standard encoder-decoder architecture. It takes a sequence of input symbol representations and maps them to a sequence of continuous representations via the encoder. The decoder then generates an output sequence of symbols one element at a time, auto-regressively consuming previously generated symbols as additional input. Both the encoder and decoder are stacks of layers composed of multi-head self-attention and position-wise fully connected feed-forward networks, with residual connections and layer normalization. The model uses learned embeddings for input and output tokens with sinusoidal positional encodings, and a shared weight matrix for the two embedding layers and the pre-softmax linear transformation.

## Components

### Encoder
The encoder is composed of a stack of \(N=6\) identical layers. Each layer has two sub-layers: the first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. A residual connection is employed around each of the two sub-layers, followed by layer normalization. The output of each sub-layer is \(\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))\), where \(\mathrm{Sublayer}(x)\) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension \(d_{\text{model}}=512\).

### Decoder
The decoder is also composed of a stack of \(N=6\) identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, residual connections are employed around each of the sub-layers, followed by layer normalization. The self-attention sub-layer in the decoder stack is modified to prevent positions from attending to subsequent positions. This masking, combined with the fact that the output embeddings are offset by one position, ensures that the predictions for position \(i\) can depend only on the known outputs at positions less than \(i\).

### Scaled Dot-Product Attention
The input consists of queries and keys of dimension \(d_k\), and values of dimension \(d_v\). The attention function is computed on a set of queries simultaneously, packed together into a matrix \(Q\). The keys and values are also packed together into matrices \(K\) and \(V\). The matrix of outputs is:
\[\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V\]
The scaling factor \(\frac{1}{\sqrt{d_k}}\) is used to counteract the effect of large dot products for larger values of \(d_k\), which would push the softmax function into regions where it has extremely small gradients.

### Multi-Head Attention
Instead of performing a single attention function with \(d_{\text{model}}\)-dimensional keys, values and queries, the queries, keys and values are linearly projected \(h\) times with different, learned linear projections to \(d_k\), \(d_k\) and \(d_v\) dimensions, respectively. On each of these projected versions, the attention function is performed in parallel, yielding \(d_v\)-dimensional output values. These are concatenated and once again projected, resulting in the final values.
\[\begin{aligned}
    \mathrm{MultiHead}(Q, K, V) &= \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O\\
    \text{where}~\mathrm{head_i} &= \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)\\
\end{aligned}\]
Where the projections are parameter matrices \(W^Q_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}\), \(W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}\) and \(W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}\). In this work \(h=8\) parallel attention layers are employed, with \(d_k=d_v=d_{\text{model}}/h=64\). Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

### Position-wise Feed-Forward Networks
Each of the layers in the encoder and decoder contains a fully connected feed-forward network, applied to each position separately and identically. It consists of two linear transformations with a ReLU activation in between.
\[\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2\]
The linear transformations are the same across different positions, but use different parameters from layer to layer. The dimensionality of input and output is \(d_{\text{model}}=512\), and the inner-layer has dimensionality \(d_{ff}=2048\).

### Embeddings and Softmax
Learned embeddings are used to convert the input tokens and output tokens to vectors of dimension \(d_{\text{model}}\). A learned linear transformation and softmax function convert the decoder output to predicted next-token probabilities. The same weight matrix is shared between the two embedding layers and the pre-softmax linear transformation. In the embedding layers, those weights are multiplied by \(\sqrt{d_{\text{model}}}\).

### Positional Encoding
Since the model contains no recurrence and no convolution, "positional encodings" are added to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension \(d_{\text{model}}\) as the embeddings, so that the two can be summed. Sine and cosine functions of different frequencies are used:
\[\begin{aligned}
    PE_{(pos,2i)} = \sin(pos / 10000^{2i/d_{\text{model}}}) \\
    PE_{(pos,2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})
\end{aligned}\]
where \(pos\) is the position and \(i\) is the dimension. Each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from \(2\pi\) to \(10000 \cdot 2\pi\).

## Data Flow
1. Input tokens are converted to vectors of dimension \(d_{\text{model}}=512\) via a learned embedding, multiplied by \(\sqrt{d_{\text{model}}}\).
2. Positional encodings of dimension \(d_{\text{model}}=512\) are added to these embeddings at the bottom of the encoder stack.
3. The encoder stack processes the input: \(N=6\) identical layers, each with a multi-head self-attention sub-layer and a position-wise feed-forward network sub-layer, with residual connections and layer normalization after each sub-layer.
4. The encoder outputs a sequence of continuous representations \(\mathbf{z}\).
5. Output tokens are converted to vectors of dimension \(d_{\text{model}}=512\) via a learned embedding (shared weight matrix), multiplied by \(\sqrt{d_{\text{model}}}\).
6. Positional encodings of dimension \(d_{\text{model}}=512\) are added to these embeddings at the bottom of the decoder stack.
7. The decoder stack processes the output: \(N=6\) identical layers, each with a masked multi-head self-attention sub-layer, a multi-head encoder-decoder attention sub-layer (queries from previous decoder layer, keys and values from encoder output), and a position-wise feed-forward network sub-layer, with residual connections and layer normalization after each sub-layer.
8. The decoder output is passed through a learned linear transformation (shared weight matrix) and softmax to produce next-token probabilities.

## Key Equations
- **Scaled Dot-Product Attention:** \(\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V\)
- **Multi-Head Attention:** \(\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ..., \mathrm{head_h})W^O\) where \(\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)\)
- **Position-wise Feed-Forward Network:** \(\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2\)
- **Positional Encoding:** \(PE_{(pos,2i)} = \sin(pos / 10000^{2i/d_{\text{model}}})\) and \(PE_{(pos,2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}})\)
- **Learning Rate Schedule:** \(lrate = d_{\text{model}}^{-0.5} \cdot \min({step\_num}^{-0.5}, {step\_num} \cdot {warmup\_steps}^{-1.5})\)

## Explicit Parameters
- \(N = 6\) (number of layers in encoder and decoder stacks)
- \(d_{\text{model}} = 512\) (dimensionality of input, output, sub-layer outputs, embeddings, and positional encodings)
- \(d_{ff} = 2048\) (inner-layer dimensionality of feed-forward networks)
- \(h = 8\) (number of parallel attention heads)
- \(d_k = 64\) (dimension of keys and queries in multi-head attention, equals \(d_{\text{model}}/h\))
- \(d_v = 64\) (dimension of values in multi-head attention, equals \(d_{\text{model}}/h\))
- \(P_{drop} = 0.1\) (dropout rate for the base model)
- \(\epsilon_{ls} = 0.1\) (label smoothing value during training)
- \(\beta_1 = 0.9\), \(\beta_2 = 0.98\), \(\epsilon = 10^{-9}\) (Adam optimizer hyperparameters)
- \(warmup\_steps = 4000\) (number of linear warmup steps for learning rate)
- Token vocabulary sizes: ~37000 tokens (byte-pair encoding for English-German), 32000 tokens (word-piece vocabulary for English-French)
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
