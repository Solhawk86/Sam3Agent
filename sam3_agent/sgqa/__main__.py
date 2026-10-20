'''独立运行采样、构库和已有候选评分。'''

import argparse
import json
from pathlib import Path

import torch

from .config import load_config, load_prompt_config
from .encoder import MASFeatureEncoder
from .memory import build_memory
from .sampling import sample_support
from .scoring import SCORE_SOURCES, SGQAScorer


def write_json(path: Path, data: dict) -> None:
    '''独占保存 UTF-8 JSON，禁止隐式覆盖已有结果。'''

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main(argv: list[str] | None = None) -> None:
    '''运行与 Agent 无关的 SGQA 命令行。'''

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sample", "build-memory", "score"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", help="build-memory 复用已有抽样清单")
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--bank")
    parser.add_argument("--image")
    parser.add_argument("--candidates")
    parser.add_argument("--score-source", choices=sorted(SCORE_SOURCES))
    parser.add_argument("--scores-output")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.device:
        config["encoder"]["device"] = args.device
    torch.set_num_threads(config.get("cpu_threads", 4))
    directory = Path(args.output_dir or config["output"]["directory"]).resolve()
    if args.command == "score":
        if not all((args.bank, args.image, args.candidates, args.score_source, args.scores_output)):
            parser.error("score requires --bank --image --candidates --score-source --scores-output")
        output = Path(args.scores_output)
        if output.exists():
            raise FileExistsError(output)
        scorer = SGQAScorer.from_config(config, args.bank)
        candidates = json.loads(Path(args.candidates).read_text())
        result = scorer.score_outputs(args.image, candidates, args.score_source)
        write_json(output, result)
        print(f"Scores: {output}", flush=True)
        return
    bank_path, manifest_path = directory / "prototypes.pt", directory / "support_manifest.json"
    if manifest_path.exists() or (args.command == "build-memory" and bank_path.exists()):
        raise FileExistsError(f"Use a new output directory: {directory}")
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
    else:
        data = config["data"]
        manifest = sample_support(
            data["image_dir"], data["mask_dir"], load_prompt_config(data["prompt_config"]),
            class_mapping=data.get("class_mapping"),
            shots=data.get("shots_per_class", 50), seed=data.get("seed", 42),
        )
    if args.command == "sample":
        write_json(manifest_path, manifest)
        print(json.dumps(manifest["classes"], ensure_ascii=False, indent=2))
        print(f"Manifest: {manifest_path}", flush=True)
        return
    print(f"Loading MAS encoder; {len(manifest['samples'])} support images", flush=True)
    encoder = MASFeatureEncoder(config["encoder"])
    bank = build_memory(
        manifest, encoder,
        clusters_per_class=config.get("memory", {}).get("clusters_per_class", 4),
        seed=config["data"].get("seed", 42), progress=print,
    )
    bank.save(bank_path)
    write_json(manifest_path, bank.metadata["support"])
    write_json(directory / "build_config.json", config)
    print(f"Bank: {bank_path}; {len(bank.classes)} classes, {len(bank.prototypes)} prototypes", flush=True)


if __name__ == "__main__":
    main()
