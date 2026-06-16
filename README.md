<h1 align="center"><b>MistralSAE</b></h1>
<h3 align="center">Optimized training of sparse autoencoders on Mistral models</h3>


<p align="center">
<a href='https://remy-siahaan.com/blog/training-sae' target="_blank"><img src="https://img.shields.io/badge/-BLOG_POST-white?style=for-the-badge&logo=substack&logoColor=white&labelColor=black&color=white"></a>
    <a href="https://github.com/codcordance/mistral-sae"><img src="https://img.shields.io/badge/-Code-white?style=for-the-badge&logo=github&logoColor=white&labelColor=black&color=white" alt="GitHub"></a>
</p>

**NB: Blog post is still being written.**

MistralSAE is a tool for optimized online**¹** training of sparse autoencoders, or SAEs, on (currently) Mistral 3 models
including
- reusable custom triton kernels, autograd and wrapper for faster training and smaller VRAM footprint;
- "model slicing" optimizations for faster activation inference (and smaller VRAM footprint too);
- end-to-end configurable training pipeline, with extensive metrics logging on wandb;
- test and benchmarking suite;
- optional basic webapp to chat with a steered model.

**¹** Training performed on-the-fly by computing model activations from text batches and updating the SAE directly,
without precomputing or storing them.


## Installation

The project is compatible with **CPython version 3.11 and later** (it should work with python 3.10 too**²**) and 
**CUDA 12.6 and later** or **ROCm**. I highly recommend using `uv`. To install, clone the repository and run

```bash
uv sync --extra {cu126|cu128|cu130|cu131|rocm} [--extra steering]
```
Use the appropriate CUDA/ROCm extra marker. One can also add the `--extra steering` marker to install the requirements 
for the steering chat webapp. Please note that this will download and use**³** prebuilt the Flash Attention wheels 
provided through my [Flash Attention index](https://codcordance.github.io/flash-attn-index/) (some not built by me). 
Then, activate the environment by running

```bash
# on Linux:
source .venv/bin/activate

# on Windows:
.venv\Scripts\activate 
```

**²** I wouldn't recommend it since it's significantly [slower](https://docs.python.org/3/whatsnew/3.11.html#whatsnew311-faster-cpython) and doesn't support typing/[TOML](https://peps.python.org/pep-0680) parsing in 
the Standard Library like the latter versions do (backward compatibility is achieved with 
[tomli](https://pypi.org/project/tomli/) and [typing_extensions](https://github.com/python/typing_extensions)).

**³** Not on ROCm. Please refer to the [official repository](https://github.com/Dao-AILab/flash-attention) for the 
installation instructions. There is also one missing wheel for Python 3.14 on windows and CUDA 12.8 (the CUDA 12.6 
version should work in replacement).

## Usage

Most of the features can be used through the CLI. Run `mistralsae [--help]` or `mistralsae <command> [-help]` to
display help/syntax. Please consult the **[cli documentation](docs/cli.md)** for more information. Here are the main
uses of the cli:

### Training

```bash
mistralsae train
```

You can configure the pipeline before by creating the config with `mistralsae config create`. You will also need to 
authentify yourself with the `wandb login` comand before.

The current training setup
relies on the following datasets:
- [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)
- [PleIAs/French-PD-Books](https://huggingface.co/datasets/PleIAs/French-PD-Books)
- [OpenLLM-France/Claire-Dialogue-French-0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-French-0.1)

The last one being a gated dataset, you will need to request access and login before training (you can run 
`hf auth login` to do so). Please refer to the [config documentation](docs/config.md) and 
[components documentation](docs/components.md) for details on the implementation and on the list of logged metrics.
Also see the [Extending to other models and datasets](#extending-to-other-models-and-datasets) section below.

### WebUI (chat with steered model)

```
mistralsae app
```

If you just want to test the steering without running the whole training, you can download my public checkpoint on
`mistralai/Mistral-Small-3.2-24B-Instruct-2506` by running `mistral_sae checkpoint download` (or override the default 
with the `MSAE_HF_SAE_REPO` env variable). _The default feature (184859) is the Eiffel Tower feature._

## Extending to other models and datasets

Out of the box the code supports two model families — **Mistral 3** (`model_family = "mistral"`, the default) and
**MiniMax-M3** (`model_family = "minimax"`, see [below](#minimax-m3-and-large-multi-gpu-models)) — and the datasets
listed above. While it should work as is on base 
models, please note it is formatting data with an instruct template. 

The code can easily be adapted to other models and datasets. 
- The `encoders`, `decoders` and `kernels` submodules do not depend on any other component (config, logger, ...), and
can thus be imported and used as is. Like the name suggests, they contain the different implementations (triton kernel,
autograd and wrapper) for the sae encoder and decoder part. For more details, please consult the code and the
[components documentation](docs/components.md). 
- To add a new dataset, create a subclass of `TextDataset` in the data module and implement `parse_entry(self, entry)`,
which must return a list of conversations (each conversation is a list of Mistral `ChatMessageType` messages). In `__init__`,
call `super().__init__(path, split, prob)` to register the Hugging Face dataset path, split, and sampling probability
used by `TextDatasetsManager`. Loading, shuffling/reloading, and conversion to `ChatCompletionRequest` are already
handled by the base class. For concrete patterns, see `DS_PDBooks`, `DS_Claire`, and `DS_Tulu` in
[`text_datasets.py`](src/mistral_sae/data/text_datasets.py).

### MiniMax-M3 and large multi-GPU models

The `minimax` family targets very large models that ship their own (MoE / sparse-attention) modeling behind
`trust_remote_code` and do not fit on a single GPU. Rather than physically slicing the layer stack (as the Mistral
path does), it loads the stock `AutoModelForCausalLM`, **shards it across GPUs** with accelerate's `device_map`, and
extracts the residual stream by **hooking the decoder layer feeding the SAE** — optionally **early-exiting** the
forward pass right after it to skip the upper layers and the LM head. This is implemented in
[`MiniMaxModelForSAE`](src/mistral_sae/lm/_minimax_model_for_sae.py) and selected by `build_model_for_sae()`.

Setup:

```bash
uv sync --extra {cu126|cu128|cu130|cu131|rocm} --extra minimax
MSAE_CONFIG_PATH=msae-config.minimax.example.toml mistralsae train
```

Key configuration knobs (see [`msae-config.minimax.example.toml`](msae-config.minimax.example.toml)):

| Field (`[llm]`) | Purpose |
|---|---|
| `model_family = "minimax"` | use the hooked HF extraction path |
| `trust_remote_code = true` | required for MiniMax's custom remote config |
| `device_map = "auto"` | shard the ~428B MoE across all visible GPUs (≈854 GB BF16 fits on 8×B200) |
| `max_memory = {...}` | per-device caps; set `"cpu" = "0GiB"` to forbid CPU/disk offload |
| `early_exit = true` | stop the forward right after `sae_layer` (large FLOP saving) |
| `sae_layer` | residual stream captured **after** this many decoder layers (1..`num_hidden_layers`) |
| `attention_implementation` | tries `sdpa`/`flash_attention_2`; falls back to the model default if rejected |

Notes:
- **`torch.compile` is force-disabled** for this family (incompatible with `device_map` and custom MoE code).
- The data layer is model-agnostic: conversations are tokenized through the model's own `chat_template`
  ([`HFBatchTokenizer`](src/mistral_sae/lm/_hf_tokenizer.py)), so no `mistral-common` template is involved.
- `device_map="auto"` uses **pipeline-style** sharding (layers split across GPUs). It maximizes the model size you
  can host; for maximum *throughput* you may prefer tensor parallelism (e.g. serving the model separately) — out of
  scope here, but the extraction interface is agnostic to how the model is placed.
- The MiniMax-M3 modeling is **not** in its HF repo (only a remote `AutoConfig`); it must exist in your installed
  `transformers` (architecture `MiniMaxM3SparseForCausalLM`). Upgrade/patch `transformers` if AutoModel resolution fails.

## Benchmark and test results

Benchmark and test results can be found in [benchmarks.md](docs/benchmarks.md). The default config is based on the
optimal settings for training a "dynamic" (classic ReLU) SAE on an RTX PRO 6000 Blackwell GPU.

---

#### Planned Features

Currently the TopK implementation is not completed (the auxiliary loss is not correctly computed as described in OpenAI
paper). I plan to work on that (and dead latent resampling) when I have time, along with new implementations for 
JumpReLU or Gated SAEs. I'll maybe work on support for more models and datasets too.

#### Acknowledgments

This project is inspired by and benefits from the following works:

- Templeton, et al.,
"[Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/)",
Transformer Circuits Thread, 2024 ;
- Bricken, et al.,
"[Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/)",
Transformer Circuits Thread, 2023 ;
- Gao, et al.,
"[Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093)",
OpenAI, 2024 ;
- Anthropic, 
"[The Golden Gate Claude](https://www.anthropic.com/news/golden-gate-claude)", 2024 ;
- Anthropic, 
"[Transformer Circuits Update (June 2024)](https://transformer-circuits.pub/2024/june-update/index.html)", 2024 ;
- Anthropic,
"[Transformer Circuits Update (April 2024) — Training SAEs](https://transformer-circuits.pub/2024/april-update/index.html#training-saes)",
2024 ;
- Anthropic, 
"[Transformer Circuits Update (January 2025)](https://transformer-circuits.pub/2025/january-update/index.html)", 2025.