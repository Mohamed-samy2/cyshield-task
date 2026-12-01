# LLM inference: vLLM on Kaggle

`Qwen/Qwen2.5-3B-Instruct` served by vLLM with an OpenAI-compatible API on port 8000, inside [llm_inference.ipynb](../notebooks/llm_inference.ipynb).

**Status:** not yet run on Kaggle. Use a GPU T4 accelerator with Internet on.

## Server settings

| Flag | Value | Reason |
|---|---|---|
| `--dtype` | `half` | A T4 does not support bfloat16 |
| `--max-model-len` | 8192 | The chat's history and tool limits assume this context |
| `--gpu-memory-utilization` | 0.85 | The query embedder runs on the CPU |
| `--enable-auto-tool-choice --tool-call-parser hermes` | | Turns Qwen's tool calls into OpenAI `tool_calls` |

vLLM is installed in a separate environment (`/kaggle/tmp/vllm-env`) so its packages do not clash with Kaggle's. Its version is not pinned. The server log is `/kaggle/tmp/vllm.log`.

## Using it for task 2

The same server can host the classifier: run the cells of sections 1 and 2, then call the API. A LoRA adapter is added with `--enable-lora --lora-modules <name>=<path>` and selected by passing `<name>` as the model.
