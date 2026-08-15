# Butterfly: How I Fit a 12M-Parameter Language Model into 8 MB on ShrikeFi

*Building an educational TinyStories model for an ESP32-S3 + FPGA board with no PSRAM.*

I wanted to build a language model that people could study as a complete system. That meant starting with a model small enough to understand, train, export, and run without hiding the difficult parts behind a large framework or a remote inference service.

The objective was not to build a general-purpose assistant. Butterfly is a small, decoder-only language model trained to generate short stories. Its value is that the entire path is visible: text becomes tokens, tokens pass through a Transformer, training adapts the parameters, quantization reduces the storage cost, and an embedded runtime generates the next token on a microcontroller.

I also wanted the deployment target to impose a real constraint. The target board was the Vicharak ShrikeFi with an ESP32-S3, 8 MB of flash, and no PSRAM installed. The model, tokenizer data, application, and supporting metadata all had to share that flash.

The result is Butterfly 12M TinyStories:

- 11,689,632 trainable parameters
- 6 Transformer decoder layers
- 12,288-token vocabulary
- 128-token context
- INT4 weights
- Dynamic INT8 activations
- INT8 KV cache
- A 6,199,216-byte deployment artifact
- No PSRAM requirement

The model is available as [riddhiraj/Butterfly-12M-TinyStories on Hugging Face](https://huggingface.co/riddhiraj/Butterfly-12M-TinyStories).

## The project that prompted this experiment

I started this project after seeing the viral [ESP32-AI demonstration by slvDev](https://github.com/slvDev/esp32-ai). That project runs a 28.9-million-parameter language model on an ESP32-S3. It uses Per-Layer Embeddings, stores most parameters in flash, and reports 9.88 tokens per second.

The demonstration made the memory tradeoff concrete. It also used a larger memory configuration than the ShrikeFi unit available to me:

| | ESP32-AI demo | Butterfly on ShrikeFi |
| --- | ---: | ---: |
| parameters | 28.9M | 11.69M |
| flash | 16 MB | 8 MB |
| PSRAM | 8 MB | None |
| quantized model | 14.9 MB | ~5.2 MB |
| PLE table parameters | About 25M | 7,077,888 |
| generation rate | 9.88 tps | ~0.8S tps |

I did not try to reproduce the larger parameter count. I changed the question: what architecture could fit a useful learning model, its vocabulary, and its runtime into an 8 MB device with no external RAM?

That difference shaped the vocabulary, hidden width, number of layers, attention layout, context length, quantization scheme, and flash format.

## Why use ShrikeFi

[ShrikeFi](https://store.vicharak.in/?product=shrikefi&post_type=product&name=shrikefi) combines an ESP32-S3 with a 1,120-LUT FPGA on a compact development board. It includes wireless connectivity, breadboard-compatible headers, PMOD and Qwiic connectivity, and 8 MB of QSPI flash. At the time of writing, the Vicharak store lists the board starting at ₹849.

That makes ShrikeFi one of the most affordable development boards in its class: a board that combines a connected microcontroller and a small FPGA. This matters for education. A learner can study embedded C, wireless systems, digital logic, hardware/software interfaces, and small-model inference on the same board.

Butterfly currently runs on the ESP32-S3. It does not use the FPGA for acceleration. The FPGA remains available for later experiments, but I do not count it as part of the current result.

The specific board used for Butterfly has 8 MB of flash and no PSRAM. To my knowledge, this is the first documented 12M-class language model demonstrated on ShrikeFi. It generated text end to end on the board. I have not completed or published a formal latency and memory benchmark, so this article does not make a tokens-per-second claim.

## A language model in practical terms

A causal language model receives a sequence of token IDs and predicts a probability distribution for the next token. It repeats that operation to generate text.

For example, a tokenizer can split `Once upon a time` into several token IDs. The model processes those IDs and produces one score, called a logit, for every token in its vocabulary. A decoding rule selects the next token. The selected token is appended to the context, and the model runs again.

During training, the input and target are shifted by one position:

```text
Input:   <bos> Once upon a time
Target:  Once  upon a time ...
```

The training loss increases when the model assigns low probability to the correct next token. Gradient descent adjusts the model parameters to reduce that loss.

### Tokens

A token is a unit produced by a tokenizer. It can represent a word, part of a word, punctuation, whitespace, or a byte sequence. Butterfly uses a byte-level BPE tokenizer with 12,288 entries.

The tokenizer also defines four special tokens:

| Token | ID | Purpose |
| --- | ---: | --- |
| `<pad>` | 0 | Padding |
| `<bos>` | 1 | Beginning of a sequence |
| `<eos>` | 2 | End of a sequence |
| `<unk>` | 3 | Unknown token fallback |

Byte-level tokenization ensures that arbitrary text can still be represented even when a complete word is not present in the vocabulary.

### Parameters

A parameter is a learned number. Parameters appear in embedding tables, attention projections, feed-forward layers, normalization weights, and other learned transformations.

Parameter count alone does not tell us how much computation a model performs. Butterfly has a large Per-Layer Embedding table. For a given input token, the runtime looks up one row from that table. It does not multiply the current hidden state by every entry in the table. Dense layer parameters and lookup-table parameters therefore have different execution costs even though both count as parameters.

### Context

The context is the token sequence available when the model predicts the next token. Butterfly supports at most 128 tokens. A shorter context reduces KV-cache memory and attention work, but it also limits how much earlier text the model can use.

The 128-token limit is appropriate for TinyStories demonstrations. It is not appropriate for long documents or extended conversations.

### Why the number of bits matters

The same parameter can be stored at different numerical precisions. Lower precision reduces storage and memory bandwidth, but it also introduces rounding error.

For 11,689,632 parameters, the nominal weight storage is:

| Precision | Bytes per parameter | Nominal storage |
| --- | ---: | ---: |
| FP32 | 4 | 46,758,528 bytes, or 44.59 MiB |
| FP16/BF16 | 2 | 23,379,264 bytes, or 22.30 MiB |
| INT8 | 1 | 11,689,632 bytes, or 11.15 MiB |
| INT4 | 0.5 | 5,844,816 bytes, or 5.57 MiB |

An 8 MB flash device cannot hold the FP32, FP16, or INT8 versions once firmware and metadata are included. INT4 provides enough room, but only if the architecture and file format are also designed around the flash budget.

The final Butterfly artifact is 5.91 MiB rather than the nominal 5.57 MiB. The difference comes from quantization scales, FP32 normalization weights, tokenizer data, tensor descriptors, alignment, a file header, and a short default prompt for the firmware demo.

## Dataset: TinyStoriesV2-GPT4

Butterfly was trained from scratch on the GPT-4-only version of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The [TinyStories paper](https://arxiv.org/abs/2305.07759) introduced a synthetic dataset of short stories that use vocabulary understandable to young children. The dataset was designed to study whether much smaller language models can still learn coherent English.

That makes it useful for this project. A 12M-parameter model does not have enough capacity to learn broad factual knowledge, instruction following, programming, many languages, and long-context reasoning. Restricting the domain to short, simple stories makes the training objective more realistic and keeps the output easy to inspect.

The exact dataset revision used for Butterfly contains:

| Split | Stories | Encoded tokens | Raw text size |
| --- | ---: | ---: | ---: |
| Training | 2,717,489 | 536,342,316 | 2,227,753,162 bytes |
| Validation | 27,628 | 5,416,175 | 22,502,601 bytes |

The training text is about 2.23 GB in decimal units. Dataset files were pinned by revision and SHA-256 hash so the input to the training pipeline can be checked later. The dataset release is marked CDLA-Sharing-1.0.

I trained the 12,288-entry byte-level BPE tokenizer on 300,000 training stories. Each encoded story was stored with a beginning token and an end token. The complete encoded training stream uses unsigned 16-bit token IDs because the vocabulary is smaller than 65,536 entries.

## Butterfly architecture

Butterfly is a decoder-only causal Transformer with a custom Per-Layer Embedding branch. It was sized as a complete flash-and-memory system rather than scaled down from an existing desktop model after training.

The main configuration is:

| Component | Value |
| --- | ---: |
| Vocabulary | 12,288 |
| Hidden width | 192 |
| Decoder layers | 6 |
| Query heads | 6 |
| KV heads | 2 |
| Head dimension | 32 |
| Feed-forward width | 384 |
| PLE dimension per layer | 96 |
| Maximum context | 128 tokens |
| RoPE theta | 10,000 |
| RMSNorm epsilon | `1e-6` |

---

> **Figure 1 — Butterfly 12M architecture diagram**  
> Insert the architecture image here.

---

The following sections describe each stage in the architecture.

### Token embedding and tied output head

The input token table has shape `12,288 × 192`. It maps each token ID to a 192-dimensional vector. This table contains 2,359,296 parameters.

The same table is used as the output classifier. After the final decoder layer and final RMSNorm, the model computes logits by comparing the hidden state with every token row. Tying the input and output table avoids a second `12,288 × 192` matrix, saving another 2,359,296 parameters.

The tied table still has two different runtime behaviors. Input processing reads one token row. Output generation scans all 12,288 rows to find the next token.

### Per-Layer Embeddings

The memory strategy was informed by Per-Layer Embeddings, or PLE, used in [Google's Gemma 3n](https://developers.googleblog.com/en/introducing-gemma-3n). PLE reduces active memory requirements by keeping a large learned table in storage and fetching only the entries needed for the current tokens.

Butterfly uses its own compact PLE branch. The main PLE table has shape:

```text
12,288 tokens × (6 layers × 96 dimensions)
```

This produces a `12,288 × 576` table containing 7,077,888 parameters. It is the largest parameter group in the model.

For each input token, Butterfly creates two PLE signals:

1. It looks up the token's 576-dimensional row in the learned PLE table.
2. It projects the token's 192-dimensional model embedding to 576 dimensions, scales it, reshapes it into six 96-dimensional slices, and applies RMS normalization.

The model combines these two signals and assigns one 96-dimensional slice to each decoder layer.

Inside a decoder block, the current 192-dimensional hidden state passes through a `192 → 96` gate with GELU activation. The gate is multiplied element by element with that layer's PLE slice. A `96 → 192` projection and RMSNorm then return the result to model width before a residual addition.

The PLE branch starts as an exact no-op. Its final normalization weight is initialized to zero, so the main Transformer path can begin learning before the PLE residual contributes a large random signal.

PLE is also why parameter count and dense compute need to be discussed separately. The 7.08M-entry PLE table represents 60.55% of Butterfly's parameters, but inference reads only the current token's row.

### Grouped-query causal attention

Each decoder layer begins with RMSNorm followed by grouped-query attention.

The 192-dimensional hidden state is projected into:

- Six query heads
- Two key heads
- Two value heads
- 32 dimensions per head

Three query heads share each key/value head. During desktop training, keys and values are repeated to match the six query heads for the attention operation. On the microcontroller, the KV cache stores only the two original KV heads.

This reduces KV-cache storage by a factor of three compared with storing six key heads and six value heads.

Rotary Position Embeddings, or RoPE, are applied to queries and keys. RoPE encodes position by rotating pairs of head dimensions using position-dependent sine and cosine values. Butterfly uses a theta value of 10,000.

The attention mask is causal. A token can attend to itself and earlier positions, but not future positions. Attention output passes through a `192 → 192` projection and is added back to the residual stream.

### SwiGLU feed-forward block

After attention, a second RMSNorm feeds a SwiGLU block. Two separate `192 → 384` projections produce a gate and an up-projected value:

```text
SwiGLU(x) = down(SiLU(gate(x)) × up(x))
```

The element-wise product passes through a `384 → 192` down projection. Its output is added to the residual stream.

SwiGLU uses more projections than a basic two-layer MLP, but it gives the model a learned multiplicative gate while keeping the intermediate width at 384.

### Normalization and residual layout

Butterfly uses pre-normalization for attention and the feed-forward block. RMSNorm divides each vector by its root-mean-square magnitude and applies a learned per-dimension weight. It does not subtract the mean.

Each decoder block has three residual updates in this order:

1. RMSNorm, grouped-query attention, output projection, residual addition
2. RMSNorm, SwiGLU feed-forward network, residual addition
3. PLE gate, PLE projection, RMSNorm, residual addition

After all six blocks, a final RMSNorm prepares the hidden state for the tied output classifier.

The linear projections have weights but no bias vectors. Removing biases reduces parameter and file-format complexity. The deployment artifact contains 77 named tensors, including two-dimensional quantized weights and one-dimensional FP32 normalization weights.

### Parameter distribution

The final trainable parameter count is exactly 11,689,632:

| Parameter group | Parameters | Share |
| --- | ---: | ---: |
| PLE lookup table | 7,077,888 | 60.55% |
| Tied input/output embedding | 2,359,296 | 20.18% |
| Dense Transformer and PLE core | 2,252,448 | 19.27% |
| **Total** | **11,689,632** | **100%** |

This distribution is deliberate. It provides token-specific, layer-specific capacity in flash while keeping the repeatedly active dense core smaller.

## Training Butterfly

I trained Butterfly from scratch on an NVIDIA RTX 5070 with 8 GB of VRAM. Training used BF16 automatic mixed precision for the floating-point phase and simulated deployment quantization during the final phase.

The main training configuration was:

| Setting | Value |
| --- | ---: |
| Random seed | 1337 |
| Optimizer steps | 25,000 |
| Sequence length | 128 |
| Micro-batch | 32 sequences |
| Gradient accumulation | 8 |
| Effective batch | 256 sequences |
| Tokens per optimizer update | 32,768 |
| Total sampled tokens | 819,200,000 |
| Warmup | 500 steps |
| Peak learning rate | `8e-4` |
| Minimum learning rate | `8e-5` |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| QAT phase | Final 1,500 steps |

The optimizer was AdamW with beta values `0.9` and `0.95` and epsilon `1e-8`. The learning rate increased linearly during the first 500 steps and then followed a cosine schedule down to `8e-5`.

### Why I do not report conventional epochs

The batcher samples random contiguous regions from the encoded token stream. It does not walk through every story exactly once before starting a new epoch.

The full run processed:

```text
25,000 steps × 32 sequences × 8 accumulation steps × 128 tokens
= 819,200,000 tokens
```

The encoded training set contains 536,342,316 tokens. The run therefore processed about 1.53 dataset-equivalents. This is a useful scale comparison, but it is not the same as 1.53 deterministic epochs because training windows were sampled randomly.

### Evaluation and checkpoint selection

Training evaluated the model every 250 steps using a fixed validation sampler. Each scheduled evaluation covered 40 batches of 32 sequences, or 163,840 target tokens.

The best floating-point checkpoint appeared at step 23,250:

```text
Validation loss: 1.560850
Perplexity:      4.762869
```

Quantization-aware training began at step 23,500. The transition initially increased validation loss because the forward pass started simulating INT4 weights and INT8 activations.

The best quantized checkpoint appeared at step 23,750:

```text
Validation loss: 1.614440
Perplexity:      5.025074
```

The final step reached a quantized perplexity of 5.125275, which was slightly worse. The deployment checkpoint is therefore the best QAT checkpoint from step 23,750 rather than the final model state.

The training log records about 4,419 seconds from the first step through the final evaluation, or approximately 74 minutes. Samples were also generated every 1,000 steps to provide a direct qualitative check alongside validation perplexity.

## Quantization-aware training

Quantization is not only a file conversion step. Rounding weights and activations changes the model's calculations. A model trained only in floating point can lose more quality when those changes are applied after training.

Butterfly used quantization-aware training for the final 1,500 optimizer steps. That phase processed 49,152,000 tokens, equal to 6% of the complete training run.

During QAT, the model retained floating-point master parameters for optimization. Its forward pass simulated the values that the embedded runtime would see. A straight-through estimator treated the rounding operation as pass-through during backpropagation, allowing gradients to update the master weights.

### INT4 weights

Every two-dimensional weight tensor is divided into groups of 128 values along its input dimension. Each group uses symmetric signed quantization:

```text
scale = max(abs(group)) / 7
q = round(weight / scale), clipped to [-7, 7]
```

The scale is rounded to FP16. Quantized values are packed two per byte, with the first value in the low nibble. Using `[-7, 7]` keeps positive and negative range symmetric.

At runtime, a matrix multiplication processes one group at a time. INT4 weights and INT8 activations are multiplied into an INT32 accumulator. The accumulator is then scaled back to a floating-point result using the weight and activation scales.

One-dimensional RMSNorm weights remain FP32. They are small compared with the embedding and projection matrices, and retaining them avoids adding another quantized normalization path.

### Dynamic INT8 activations

Inputs to quantized linear layers use dynamic symmetric INT8 quantization. For each input vector, the runtime finds the largest absolute value and computes:

```text
activation_scale = max(abs(vector)) / 127
```

The scale is rounded through FP16, and vector entries are rounded and clipped to `[-127, 127]`. Dynamic scaling adapts to the magnitude of each vector instead of relying on one global calibration range.

### INT8 KV cache

The attention cache stores keys and values as INT8. Each token, layer, and KV head has an FP16 scale. With six layers, two KV heads, 128 positions, and 32 values per head, the key and value data together occupy 98,304 bytes. Their FP16 scales occupy another 6,144 bytes.

The complete set of known static model workspaces, including the KV cache, activation buffers, attention scores, and quantization buffer, occupies about 120,448 bytes. This does not include every byte used by the firmware, Arduino framework, stack, or heap, so it is not presented as a total SRAM benchmark.

## The `SHRKLM1` flash format

The deployment exporter writes a custom binary named `model.bin`. Its format identifier is `SHRKLM1`.

The binary contains:

- A 128-byte model header
- Tensor descriptors with shapes, data offsets, scale offsets, and data types
- The short default prompt as token IDs
- A vocabulary index and decoded token bytes
- Packed INT4 tensor data
- FP16 quantization scales
- FP32 normalization tensors
- A CRC32 value for the payload

The tokenizer's Python implementation is not required on the microcontroller. The binary includes enough decoded vocabulary data to turn generated token IDs back into text. A separate host-side script can encode a new prompt and send its token IDs over USB serial.

The default prompt stored in the binary is runtime data:

```text
Once upon a time, a little robot
```

It is not part of the learned model parameters. The PLE table also does not contain a stored prompt; it contains learned token-specific vectors shared by all inputs.

### Reading weights from flash

The model occupies 6,199,216 bytes, or 5.91 MiB. The firmware places it in a 6.5 MiB data partition beginning at flash offset `0x180000`. This leaves 616,528 bytes, about 602 KiB, of unused space in the model partition.

The application partition is approximately 1.44 MiB. Together with NVS, PHY data, and the model partition, the layout reaches the end of the 8 MB flash device.

At startup, the firmware reads the model header, verifies the expected architecture, memory-maps the model partition, and checks the payload CRC32. Weights remain in flash. The runtime unpacks and scales them as individual embeddings and matrix rows are needed.

This design avoids copying the 5.91 MiB model into RAM. SRAM is reserved for the current hidden state, intermediate vectors, attention scores, quantization buffers, and KV cache.

## Generation and the golden check

The firmware uses greedy decoding. It selects the token with the largest output logit at every step. There is no temperature or random sampling in that path.

Greedy decoding is useful for verification because it is deterministic. The release records a fixed prompt and 24 expected generated tokens. The resulting text is:

> Once upon a time, a little robot was walking through the woods. He was very curious and wanted to explore. He saw a big tree and decided to climb

This is the golden generation. “Golden” does not mean that the story is the model's best output. It means the token sequence is the expected reference output for a specific model, prompt, and decoding configuration.

The public Transformers implementation reproduces that token sequence. The golden test can also be used to compare an embedded runtime against the packaged model. If a future change produces different logits or tokens, intermediate golden tensors help locate whether the difference starts in embedding lookup, attention, a decoder block, final normalization, or the output head.

On-board generation completed successfully. Formal measurements for tokens per second, free internal RAM, and the largest free memory block still need a controlled benchmark run, so I am keeping performance numbers out of this article.

## What Butterfly can and cannot do

Butterfly is trained to continue short English stories. It can produce locally coherent sentences, simple characters, actions, objects, and story-like sequences.

It is not trained as a chat model. It does not have instruction tuning, preference tuning, tool use, retrieval, or a factual corpus. It should not be used as a factual source, safety-critical component, or general assistant.

The context limit is 128 tokens. Stories can become repetitive or inconsistent as generation continues. Synthetic training data can also contain undesirable patterns, and a small model has limited capacity to recover from an unusual prompt.

The model is useful because these limits are visible. A learner can connect model width, context, vocabulary, parameter allocation, training loss, quantization error, and generated text without needing a multi-GPU system.

## Running the public model

The Hugging Face repository contains the tokenizer, SafeTensors weights, custom Transformers configuration and modeling code, metrics, deployment manifest, and the embedded `model.bin` artifact.

Install PyTorch and Transformers:

```bash
pip install torch "transformers>=4.57,<5"
```

Then load the model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "riddhiraj/Butterfly-12M-TinyStories"

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    trust_remote_code=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
)

inputs = tokenizer("Once upon a time", return_tensors="pt")
output = model.generate(
    **inputs,
    max_new_tokens=80,
    do_sample=True,
    temperature=0.8,
    top_k=20,
)

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The default Transformers forward path simulates the QAT INT4 weights and dynamic INT8 activations. The SafeTensors file retains the learned floating-point master parameters from which that simulation is computed.

Because Butterfly is a custom architecture, `trust_remote_code=True` is required. Users should inspect custom modeling code before executing it, as they should for any repository that uses this option.

## Why the model is called Butterfly

Shrikes are predatory birds. I decided to name model families designed for Shrike boards after insects.

Butterfly is the family name for generative language models above the 10M-parameter class. The full release name follows a practical convention:

```text
Butterfly-12M-TinyStories
```

It identifies the family, approximate parameter class, and training domain. Future Butterfly releases can keep the same structure while changing the size or dataset.

I am also working on smaller, task-focused models under the Bumblebee name. Those models target useful embedded tasks with much smaller parameter and deployment budgets.

## What I learned

The main result is not that an ESP32-S3 replaces a desktop language model. It does not. The result is that the entire language-model stack can be reduced to a size that learners can train, inspect, modify, and deploy on affordable hardware.

The 8 MB limit forced every design choice to be explicit:

- Vocabulary size affects both the token embedding and output computation.
- Context length affects attention work and KV-cache memory.
- Grouped-query attention reduces cache storage.
- PLE adds token-specific capacity without turning every parameter into dense compute.
- Tied embeddings avoid a second large vocabulary matrix.
- QAT reduces the difference between training arithmetic and deployment arithmetic.
- A flash-native file format avoids loading the model into RAM.
- Checkpoint selection matters because the final QAT step is not always the best one.

Starting small does not remove the important parts of language-model development. It makes them easier to see. Butterfly provides one complete example, from 2.7 million synthetic stories to a 6.2 MB artifact generating text on ShrikeFi.

Smaller Bumblebee models are coming next.

## References

- [Butterfly-12M-TinyStories on Hugging Face](https://huggingface.co/riddhiraj/Butterfly-12M-TinyStories)
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
- [TinyStories dataset on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)
- [Running a 28.9M parameter LLM on a microcontroller](https://github.com/slvDev/esp32-ai)
- [Google: Announcing Gemma 3n preview](https://developers.googleblog.com/en/introducing-gemma-3n)
- [Vicharak ShrikeFi product page](https://store.vicharak.in/?product=shrikefi&post_type=product&name=shrikefi)
- [Vicharak Shrike hardware overview](https://github.com/vicharak-in/shrike)
