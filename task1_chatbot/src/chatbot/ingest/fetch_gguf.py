"""Download the GGUF model for llama.cpp (the default is about 2.1 GB)."""

from huggingface_hub import hf_hub_download

from chatbot.config import GGUF_DIR, GGUF_FILE, GGUF_REPO, GGUF_REVISION


def main() -> None:
    print(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION, local_dir=GGUF_DIR))


if __name__ == "__main__":
    main()
