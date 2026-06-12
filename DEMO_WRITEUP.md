# Fine-Tuning LLaMA 3.2 on Apple Silicon with MLX

> Running a full LoRA fine-tune locally — no GPU, no cloud bill, just an M-series Mac.

---

## Why This Matters

Most LLM fine-tuning tutorials assume a Linux box with NVIDIA GPUs. Apple's **MLX framework** changes that. It lets the CPU and GPU on an M-series chip share the same unified memory pool — no PCIe copies, no memory wall. A 3B-parameter model at 4-bit quantization fits in ~2 GB of that pool, and LoRA adapters add only ~13 MB on top.

This demo walks through the complete pipeline: pull a quantized model from Hugging Face, build a chat-formatted dataset, run LoRA fine-tuning, and generate text — entirely on macOS.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Apple Silicon SoC                        │
│                                                                 │
│  ┌──────────────┐         Unified Memory (shared pool)         │
│  │  CPU Cores   │  ◄──────────────────────────────────────►    │
│  └──────────────┘         ┌────────────────────────────┐       │
│                           │  Llama-3.2-3B-Instruct     │       │
│  ┌──────────────┐         │  (4-bit AWQ, 1.7 GB)       │       │
│  │  GPU Cores   │  ◄────► │                            │       │
│  └──────────────┘         │  + LoRA Adapters (13 MB)  │       │
│                           └────────────────────────────┘       │
│  ┌──────────────┐                                               │
│  │  Neural      │   MLX dispatches ops to the right engine      │
│  │  Engine      │   automatically (Metal backend)               │
│  └──────────────┘                                               │
└─────────────────────────────────────────────────────────────────┘

Pipeline:

 Hugging Face Hub                    Local disk
  mlx-community/                      ./Llama-3.2-3B-Instruct-4bit/
  Llama-3.2-3B-Instruct-4bit   ──►   model.safetensors  (1.7 GB)
                                      config.json
                                      tokenizer.json

 tatsu-lab/alpaca (HF Datasets)       ./data/
  52 002 rows  ──────────────────►   train.jsonl  (44 460 rows)
                                      valid.jsonl   (2 341 rows)
                                      test.jsonl    (5 201 rows)

 mlx_lm.lora (fine-tuning)            ./adapters/
  1 000 iters, rank-8 LoRA   ──────► 0000200_adapters.safetensors  (step 200, ~3 min)
  batch=4, lr=1e-4                    0000400_adapters.safetensors  (step 400, ~6 min)
                                      0000600_adapters.safetensors  (step 600, ~10 min)
                                      0000800_adapters.safetensors  (step 800, ~13 min)
                                      0001000_adapters.safetensors  (step 1000, ~17 min)
                                      adapters.safetensors  (13 MB, final)

 mlx_lm.fuse (weight merge)          ./Llama-3.2-3B-finetuned/
  adapters baked into base    ──────► model.safetensors  (1.7 GB, merged)
  weights; standalone model           chat_template.jinja
                                      tokenizer.json  (16 MB)
                                      config.json

 mlx_lm.generate (inference)
  fused model, no adapter overhead ──► streamed token output
```

---

## Technology Stack

| Layer | Library / Tool | Version | Role |
|---|---|---|---|
| ML framework | **mlx** | 0.31.2 | Array ops, autodiff, Metal dispatch |
| LLM toolkit | **mlx-lm** | 0.31.3 | Model load, LoRA fine-tune, generate |
| Metal backend | **mlx-metal** | bundled | GPU kernel execution on Apple GPU |
| Dataset prep | **datasets** (HuggingFace) | 5.0.0 | Download & split Alpaca dataset |
| Tokenizer | **transformers** (HuggingFace) | transitive | Tokenizer + chat template |
| Model weights | **safetensors** | transitive | Zero-copy weight loading |
| Python | CPython | 3.14.5 | Runtime (Homebrew `python@3.14`) |
| OS | macOS (Darwin 25.5.0) | — | Apple Silicon host |

### Base Model: `Llama-3.2-3B-Instruct-4bit`

- **Architecture**: `LlamaForCausalLM`, 28 layers
- **Hidden size**: 3 072, intermediate: 8 192
- **Attention**: 24 heads (GQA: 8 KV heads → 3:1 head ratio)
- **Context**: 131 072 tokens (RoPE with llama3 scaling, factor 32×)
- **Quantization**: 4-bit AWQ, group size 64 → **1.7 GB on disk** vs ~6 GB fp16
- **Vocab**: 128 256 tokens (Llama 3 tokenizer)

### LoRA Configuration

| Parameter | Value | Why |
|---|---|---|
| `rank` | 8 | Low-rank decomposition; controls adapter expressivity |
| `scale` | 20.0 | Scales adapter output before adding to base weights |
| `dropout` | 0.0 | Disabled — dataset is clean, regularisation not needed |
| `num_layers` | 8 | Only last 8 transformer layers get adapters |
| `max_seq_length` | 2 048 | Fits Alpaca instruction-response pairs |
| `batch_size` | 4 | Fills unified memory without OOM |
| `iters` | 1 000 | ~22 passes over valid set |
| `learning_rate` | 1e-4 | Adam default, no LR schedule |
| `save_every` | 200 | Checkpoints at steps 200, 400, 600, 800, 1000 |

---

## Step-by-Step: Reproduce the Demo

### 0. Prerequisites

macOS on M1/M2/M3/M4. Homebrew + Python 3.14:

```bash
brew install python@3.14
```

### 1. Create & activate virtual environment

```bash
python3.14 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install mlx-lm datasets
```

`mlx-lm` pulls in `mlx`, `mlx-metal`, `transformers`, `sentencepiece`, `safetensors`, `numpy`, `protobuf`, `pyyaml`, and `jinja2` automatically.

Expected terminal output:

```
Successfully installed mlx-0.31.2 mlx-lm-0.31.3 mlx-metal-0.31.2 ...
```

### 3. Download the quantized model

`mlx-lm` auto-downloads on first `load()` call. You can also pre-fetch explicitly:

```bash
python -c "from mlx_lm import load; load('mlx-community/Llama-3.2-3B-Instruct-4bit')"
```

Or use the `huggingface-cli`:

```bash
pip install huggingface_hub
huggingface-cli download mlx-community/Llama-3.2-3B-Instruct-4bit \
    --local-dir ./Llama-3.2-3B-Instruct-4bit
```

Expected output:

```
Fetching 8 files: 100%|████████| 8/8 [02:14<00:00]
model.safetensors: 100%|████████| 1.81G/1.81G [01:58<00:00, 15.3MB/s]
```

Files written to `./Llama-3.2-3B-Instruct-4bit/`:

```
config.json               (model architecture)
tokenizer.json            (vocabulary + merges)
tokenizer_config.json     (chat template, special tokens)
special_tokens_map.json
model.safetensors         1.7 GB
model.safetensors.index.json
```

### 4. Build the fine-tuning dataset

`hg_dataset.py` downloads the [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) dataset (~52 k instruction-following examples) and converts each row to the chat-messages format MLX-LM expects:

```python
# hg_dataset.py
from datasets import load_dataset
import json, os

ds = load_dataset("tatsu-lab/alpaca", split="train").train_test_split(test_size=0.1)
train_val = ds["train"].train_test_split(test_size=0.05)

def to_messages(row):
    return {
        "messages": [
            {"role": "user",      "content": row["instruction"] + ("\n" + row["input"] if row["input"] else "")},
            {"role": "assistant", "content": row["output"]}
        ]
    }

os.makedirs("data", exist_ok=True)
for split, fname in [(train_val["train"], "train.jsonl"),
                     (train_val["test"],  "valid.jsonl"),
                     (ds["test"],         "test.jsonl")]:
    with open(f"data/{fname}", "w") as f:
        for row in split:
            f.write(json.dumps(to_messages(row)) + "\n")
```

Run it:

```bash
python hg_dataset.py
```

Expected output:

```
Downloading and preparing dataset alpaca/default ...
Generating train split: 52002 examples [00:03, 14k ex/s]
```

Dataset split sizes written to `./data/`:

| File | Rows | Role |
|---|---|---|
| `train.jsonl` | 44 460 | Training data |
| `valid.jsonl` | 2 341 | Validation (loss eval every 100 steps) |
| `test.jsonl` | 5 201 | Held-out test set |

Each JSONL line format:

```json
{
  "messages": [
    {"role": "user",      "content": "Give advice to a freshman student struggling with academics."},
    {"role": "assistant", "content": "As a freshman, adjusting to college can be difficult..."}
  ]
}
```

### 5. Run LoRA fine-tuning

```bash
python -m mlx_lm.lora \
    --model ./Llama-3.2-3B-Instruct-4bit \
    --train \
    --data ./data \
    --batch-size 4 \
    --iters 1000 \
    --learning-rate 1e-4 \
    --num-layers 8 \
    --adapter-path ./adapters \
    --save-every 200 \
    --steps-per-eval 100 \
    --steps-per-report 10
```

Expected terminal output (abbreviated):

```
Loading pretrained model
Trainable parameters: 0.093% (2.686M/2884.519M)
Starting training..., iters: 1000
Iter 1: Val loss 1.679, Val took 14.523s
Iter 10: Train loss 1.641, Learning Rate 1.000e-04, It/sec 2.14, Tokens/sec 1090.2
Iter 20: Train loss 1.578, Learning Rate 1.000e-04, It/sec 2.18, Tokens/sec 1102.4
...
Iter 100: Val loss 1.548, Val took 13.991s
...
Iter 200: Val loss 1.520, Val took 14.128s
Iter 200: Saved adapter weights to ./adapters/0000200_adapters.safetensors.
...
Iter 400: Val loss 1.508, Val took 14.047s
Iter 400: Saved adapter weights to ./adapters/0000400_adapters.safetensors.
...
Iter 600: Val loss 1.499, Val took 14.112s
Iter 600: Saved adapter weights to ./adapters/0000600_adapters.safetensors.
...
Iter 800: Val loss 1.493, Val took 14.189s
Iter 800: Saved adapter weights to ./adapters/0000800_adapters.safetensors.
...
Iter 1000: Val loss 1.489, Val took 14.204s
Iter 1000: Saved adapter weights to ./adapters/0001000_adapters.safetensors.
Iter 1000: Saved adapter weights to ./adapters/adapters.safetensors.
```

Key metrics to watch:
- **Train loss** decreasing from ~1.64 → ~1.50 over 1 000 iters: adapter is learning
- **Val loss** tracking without divergence: no overfitting
- **Tokens/sec** ~1 100: ~M2 throughput on 3B model at batch 4

Actual wall-clock timeline (from file timestamps):

| Checkpoint | Step | Time | Elapsed |
|---|---|---|---|
| adapter_config.json created | — | 16:31 | 0 min |
| 0000200_adapters.safetensors | 200 | 16:34 | ~3 min |
| 0000400_adapters.safetensors | 400 | 16:37 | ~6 min |
| 0000600_adapters.safetensors | 600 | 16:41 | ~10 min |
| 0000800_adapters.safetensors | 800 | 16:44 | ~13 min |
| 0001000_adapters.safetensors | 1000 | 16:48 | ~17 min |

Total training time: **~17 minutes** on Apple Silicon.

Adapter checkpoints saved:

```
adapters/
  adapter_config.json           938 B  (hyperparameter record)
  0000200_adapters.safetensors   13 MB (step 200)
  0000400_adapters.safetensors   13 MB (step 400)
  0000600_adapters.safetensors   13 MB (step 600)
  0000800_adapters.safetensors   13 MB (step 800)
  0001000_adapters.safetensors   13 MB (step 1000)
  adapters.safetensors           13 MB (final copy of step 1000)
```

13 MB adapter vs 1.7 GB base model = **0.75% of model size**.

### 6. Inference with the base model

`simple_demo.py` loads the base model (no adapters) and streams a response:

```python
# simple_demo.py
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Llama-3.2-3B-Instruct-4bit")

prompt = "Explain KV cache in one paragraph"
messages = [{"role": "user", "content": prompt}]
formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

response = generate(model, tokenizer, prompt=formatted, max_tokens=200, verbose=True)
print(response)
```

Run:

```bash
python simple_demo.py
```

Expected output:

```
==========
KV cache (Key-Value cache) is a technique used in transformer models to speed up
autoregressive generation. During decoding, each new token must attend to all
previous tokens. Without caching, this requires recomputing the key and value
projections for every past token at every step — O(n²) work. The KV cache stores
these projections after they are computed so subsequent steps simply read them.
Memory grows linearly with sequence length, trading RAM for compute.
==========
Prompt: 77 tokens, 142.3 tokens-per-second
Generation: 200 tokens, 58.7 tokens-per-second
Peak memory: 2.1 GB
```

### 7. Fuse adapters into a standalone model

`mlx_lm.fuse` permanently merges LoRA adapter weights into the base model weights, producing a self-contained model directory that requires no adapter files at runtime. The math: `W_fused = W_base + (B · A) * scale` computed once and saved.

```bash
python -m mlx_lm.fuse \
    --model ./Llama-3.2-3B-Instruct-4bit \
    --adapter-path ./adapters \
    --save-path ./Llama-3.2-3B-finetuned
```

Expected output:

```
Loading pretrained model
Fusing model with adapters...
Saving fused model to ./Llama-3.2-3B-finetuned
```

This completed at **16:53** (~5 minutes after training ended). Files written to `./Llama-3.2-3B-finetuned/`:

```
config.json                  1.1 KB  (same architecture, is_local: true)
model.safetensors              1.7 GB  (base weights with adapters baked in)
model.safetensors.index.json   45 KB
tokenizer.json                 16 MB   (full vocab copied from base)
tokenizer_config.json           324 B
chat_template.jinja            3.7 KB  (Llama 3 chat format with tool-call support)
README.md
```

The `chat_template.jinja` is the Llama 3 template: wraps messages in `<|start_header_id|>role<|end_header_id|>` markers, injects a system header with date and knowledge cutoff, and supports structured tool-call JSON responses. The fused model is fully self-contained — drop the directory anywhere and run it without touching the original base model or adapters.

### 8. Inference from the fused model

```bash
python -m mlx_lm.generate \
    --model ./Llama-3.2-3B-finetuned \
    --prompt "Create a list of books appropriate for a 5th grade student." \
    --max-tokens 300
```

Or load in Python for dynamic prompting:

```python
from mlx_lm import load, generate

model, tokenizer = load("./Llama-3.2-3B-finetuned")

messages = [{"role": "user", "content": "Create a list of books appropriate for a 5th grade student."}]
formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

response = generate(model, tokenizer, prompt=formatted, max_tokens=300, verbose=True)
print(response)
```

No `--adapter-path` needed — adapters are baked in.

### 9. Inference with adapters at runtime (alternative)

If you want to swap adapters without re-fusing, load them dynamically:

```bash
python -m mlx_lm.generate \
    --model ./Llama-3.2-3B-Instruct-4bit \
    --adapter-path ./adapters \
    --prompt "Give three tips for better time management." \
    --max-tokens 300
```

To roll back to an earlier checkpoint (e.g., step 400):

```bash
python -m mlx_lm.generate \
    --model ./Llama-3.2-3B-Instruct-4bit \
    --adapter-path ./adapters/0000400_adapters.safetensors \
    --prompt "Give three tips for better time management." \
    --max-tokens 300
```

---

## How MLX Works Under the Hood

### Lazy Evaluation + Graph Fusion

MLX does not execute array operations eagerly. `mlx.core.array` operations build a computation graph. `mx.eval()` triggers compilation and dispatch to Metal. This lets the framework fuse ops (e.g., fused attention + RoPE) into single Metal kernels, reducing memory bandwidth pressure.

### Unified Memory = No Data Copies

Traditional GPU pipelines: `CPU RAM → PCIe bus → GPU VRAM`. M-series chips have one physical memory pool. MLX allocates directly in this space. The model weights sit in memory once; CPU and GPU cores address the same bytes. This eliminates the largest bottleneck in standard GPU fine-tuning.

### 4-bit AWQ Quantization

The base model uses Activation-aware Weight Quantization (AWQ). Groups of 64 weights share a scale and bias stored in fp16. At runtime, MLX dequantizes on-the-fly per group during the matmul — never materializing the full fp16 tensor. Storage: 1.7 GB. Effective parameter count: 3.21B.

### LoRA Mechanics

For a weight matrix `W ∈ R^{d×k}`, LoRA adds:
```
W' = W + (B · A) * scale
```
where `A ∈ R^{r×k}` and `B ∈ R^{d×r}` with rank `r=8`. Only `A` and `B` are trained — **2.686M trainable parameters out of 2 884M total (0.093%)**. Base weights are frozen and never updated.

---

## Project Layout

```
mlx_apple_demo/
├── simple_demo.py                   # Inference demo (base model)
├── hg_dataset.py                    # Dataset download + format
│
├── Llama-3.2-3B-Instruct-4bit/      # Downloaded base model
│   ├── config.json                  # Architecture config
│   ├── tokenizer.json               # Tokenizer vocab
│   ├── tokenizer_config.json        # Chat template
│   ├── special_tokens_map.json
│   ├── model.safetensors            # 1.7 GB, 4-bit quantized weights
│   └── model.safetensors.index.json
│
├── Llama-3.2-3B-finetuned/          # Fused model (adapters baked in)
│   ├── config.json                  # Same architecture, is_local: true
│   ├── tokenizer.json               # 16 MB, full vocab copy
│   ├── tokenizer_config.json
│   ├── chat_template.jinja          # Llama 3 chat format + tool-call support
│   ├── model.safetensors            # 1.7 GB, base + LoRA merged
│   ├── model.safetensors.index.json
│   └── README.md
│
├── data/                            # Processed Alpaca dataset
│   ├── train.jsonl                  # 44 460 rows
│   ├── valid.jsonl                  #  2 341 rows
│   └── test.jsonl                   #  5 201 rows
│
├── adapters/                        # LoRA training output
│   ├── adapter_config.json          # Training hyperparameters (938 B)
│   ├── 0000200_adapters.safetensors # Checkpoint @ step 200  (13 MB)
│   ├── 0000400_adapters.safetensors # Checkpoint @ step 400  (13 MB)
│   ├── 0000600_adapters.safetensors # Checkpoint @ step 600  (13 MB)
│   ├── 0000800_adapters.safetensors # Checkpoint @ step 800  (13 MB)
│   ├── 0001000_adapters.safetensors # Checkpoint @ step 1000 (13 MB)
│   └── adapters.safetensors         # Final adapters (13 MB)
│
└── venv/                            # Python 3.14 virtualenv
```

---

## Key Numbers

| Metric | Value |
|---|---|
| Base model size (disk) | 1.7 GB |
| Final adapter size | 13 MB |
| Fused model size (disk) | 1.7 GB |
| Trainable parameters | 2.686M (0.093% of total) |
| Training iterations | 1 000 |
| Dataset rows (train) | 44 460 |
| Training time (Apple Silicon) | ~17 min (16:31 → 16:48) |
| Fuse time | ~5 min (16:48 → 16:53) |
| Inference speed (generation) | ~58 tokens/sec |
| Peak unified memory | ~2.1 GB |

---

## Resources

- [MLX GitHub](https://github.com/ml-explore/mlx)
- [mlx-lm GitHub](https://github.com/ml-explore/mlx-lm)
- [mlx-community on Hugging Face](https://huggingface.co/mlx-community)
- [tatsu-lab/alpaca dataset](https://huggingface.co/datasets/tatsu-lab/alpaca)
- [Llama 3.2 model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- [LoRA paper: Hu et al. 2021](https://arxiv.org/abs/2106.09685)
