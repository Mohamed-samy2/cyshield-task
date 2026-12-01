"""Download the prebuilt ONNX export of the embedding model (no torch needed)."""

from huggingface_hub import hf_hub_download

from chatbot.config import EMBEDDER_DIR, EMBEDDER_REPO


def main() -> None:
    for name in ("onnx/model.onnx", "tokenizer.json"):
        print(hf_hub_download(EMBEDDER_REPO, name, local_dir=EMBEDDER_DIR))


if __name__ == "__main__":
    main()
