# Copyright (c) 2025 National Institute of Advanced Industrial Science and Technology (AIST), Japan
#
# SPDX-License-Identifier: MIT

from argparse import ArgumentParser
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

MUSDB_MODEL_LIST = [
    "locoformer-medium.enc-crossattn96dim.dec-crossattn96dim.musical64.learnable-query",
    "locoformer-small.enc-crossattn64dim.dec-crossattn64dim.musical32.learnable-query",
    "locoformer-small.enc-crossattn64dim.dec-crossattn64dim.musical48.learnable-query",
    "locoformer-small.enc-crossattn64dim.dec-crossattn64dim.musical64.learnable-query",
]
DNR_MODEL_LIST = [
    "locoformer-medium.enc-crossattn96dim.dec-crossattn96dim.musical64.learnable-query",
    "locoformer-small.enc-crossattn64dim.dec-crossattn64dim.musical64.learnable-query",
]
MODEL_LIST = {"musdb18hq": MUSDB_MODEL_LIST, "dnr": DNR_MODEL_LIST}

REPO_ID = "kohei0209/spectral_feature_compression"
COMMIT_ID = "0827e70a9e0c6f21b9b46cb9dfe4f7e4ebd307c5"


def download_model(dst_dir: Path, model_name: str):
    # model download
    downloaded_model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"models/{dst_dir.name}/{model_name}/checkpoints/model.pth",
        revision=COMMIT_ID,
    )
    dst_model_path = dst_dir / model_name / "checkpoints" / "model.pth"
    dst_model_path.parent.mkdir(exist_ok=True, parents=True)
    if dst_model_path.exists():
        print(f"{str(dst_model_path)} is skipped as it exists")
    else:
        shutil.copyfile(downloaded_model_path, dst_model_path)

    # config download
    downloaded_config_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"models/{dst_dir.name}/{model_name}/merged_config.yaml",
        revision=COMMIT_ID,
    )
    dst_config_path = dst_dir / model_name / "merged_config.yaml"
    if dst_config_path.exists():
        print(f"{str(dst_config_path)} is skipped as it exists")
    else:
        shutil.copyfile(downloaded_config_path, dst_config_path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dst_dir", type=Path, default=Path(__file__).resolve().parent)
    args, unk_args = parser.parse_known_args()

    for dataset_name, model_list in MODEL_LIST.items():
        dst_dir = args.dst_dir / dataset_name
        for model_name in model_list:
            download_model(dst_dir=dst_dir, model_name=model_name)
