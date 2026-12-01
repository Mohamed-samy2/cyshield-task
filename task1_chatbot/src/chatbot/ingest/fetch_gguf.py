"""Download the 4-bit GGUF of Qwen2.5-3B-Instruct for llama.cpp (about 2.1 GB)."""

from huggingface_hub import hf_hub_download

from chatbot.config import GGUF_DIR

REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"


def main() -> None:
    print(hf_hub_download(REPO, FILE, revision=REVISION, local_dir=GGUF_DIR))


if __name__ == "__main__":
    main()
