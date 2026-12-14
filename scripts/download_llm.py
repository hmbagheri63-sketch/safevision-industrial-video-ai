"""
Download a GGUF LLM model into the SafeVision models directory.
"""
from pathlib import Path
from huggingface_hub import hf_hub_download

MODEL_SPECS = {
    "qwen": {
        "repo_id": "QwenLM/Qwen-7B",
        "filename": "qwen-7b.gguf",
        "output_dir": Path("models/qwen-7b-gguf")
    },
    "gemma": {
        "repo_id": "Gemma/gemma-7b-gguf",
        "filename": "gemma-7b.gguf",
        "output_dir": Path("models/gemma-7b-gguf")
    },
}


def download_model(model_name: str):
    spec = MODEL_SPECS.get(model_name)
    if not spec:
        raise ValueError(f"Unsupported model: {model_name}")
    
    output_dir = spec["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {model_name} model to {output_dir}")

    local_path = hf_hub_download(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded model to: {local_path}")
    return local_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download a GGUF LLM model for SafeVision")
    parser.add_argument("--model", choices=["qwen", "gemma"], default="qwen", help="Choose the model to download")
    args = parser.parse_args()

    download_model(args.model)
