"""Download the dataset (unmodified) into data/raw and record its revision."""

from huggingface_hub import HfApi, hf_hub_download

from chatbot.config import DATASET_FILE, DATASET_REPO, RAW_DIR


def main() -> None:
    revision = HfApi().dataset_info(DATASET_REPO).sha
    path = hf_hub_download(
        DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=revision, local_dir=RAW_DIR
    )
    (RAW_DIR / "REVISION.txt").write_text(f"{DATASET_REPO}@{revision}\n")
    print(f"{path}\nrevision {revision}")


if __name__ == "__main__":
    main()
