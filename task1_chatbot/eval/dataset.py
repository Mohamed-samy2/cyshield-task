"""The stories dataset (a pinned revision from the Hugging Face Hub), cleaned on load."""

import pandas as pd
from huggingface_hub import hf_hub_download

from cleaning import drop_repeated_lines
from config import DATASET_FILE, DATASET_REPO, DATASET_REVISION


def load_dataset() -> pd.DataFrame:
    path = hf_hub_download(
        DATASET_REPO, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION
    )
    df = pd.read_csv(path)
    assert df["id"].is_unique, "story ids must be unique"
    df["story"] = df["story"].map(drop_repeated_lines)
    return df
