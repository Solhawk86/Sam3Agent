# SAM3 Agent

The agent identifies visible categories from the selected dataset vocabulary,
then uses SAM3 text and box prompts to segment and label the image. Ground truth
is read only for offline evaluation.

## Install

### Conda (Linux x86-64, NVIDIA CUDA 12.8)

Run these commands from the repository root. The local SAM3 checkout is
`sam3/`, with weights at `sam3/sam3.pt`. Editable compatibility mode makes
the nested Python package importable from the project root.

```bash
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate sam3-agent
python -m pip install --config-settings editable_mode=compat -e ./sam3
python -c "import sam3.model_builder, sam3_agent"
```

The environment installs this project in editable mode with the development
and SGQA evaluation dependencies. It disables user-site packages to keep
the paired PyTorch and torchvision builds together. Download the SAM3
checkpoint separately.

### Existing Python environment

Install SAM3 separately, then install this project:

```bash
pip install --config-settings editable_mode=compat -e ./sam3
pip install -e .
```

The runtime requires a compatible PyTorch/CUDA environment for the selected
SAM3 checkpoint. The SAM3 repository and checkpoint documentation are the
source of truth for those requirements.

## Run

Configure an OpenAI-compatible multimodal endpoint without putting credentials
in source files:

```bash
export SAM3_AGENT_API_KEY="..."
export SAM3_AGENT_BASE_URL="https://example/v1"
export SAM3_AGENT_MODEL="your-vision-model"
```

Then run one image:

```bash
python -m sam3_agent.cli \
  --image dataset/SUIM_merged/TEST/images/d_r_1_.jpg \
  --dataset suim \
  --output-dir results/agent_output \
  --sam3-checkpoint sam3/sam3.pt
```

Select a registered dataset with `--dataset`. The command reads only the
specified image. It writes the recognition result, semantic and binary masks,
rendered image, agent history and raw segmentation responses under the output
directory.

## Python API

```python
from sam3_agent.datasets import get_dataset
from sam3_agent.inference import run_single_image_inference
from functools import partial

from sam3_agent.llm_client import send_generate_request
from sam3_agent.tools import Sam3Tool

sam_tool = Sam3Tool(
    checkpoint_path="sam3/sam3.pt",
    enable_inst_interactivity=True,
)
request = partial(
    send_generate_request,
    server_url="https://example/v1",
    model="your-vision-model",
    api_key="...",
)
result = run_single_image_inference(
    image_path="dataset/SUIM_merged/TEST/images/d_r_1_.jpg",
    vocabulary=get_dataset("suim").vocabulary,
    llm_config={"name": "vision-model"},
    send_generate_request=request,
    segmentation_tool=sam_tool,
    output_dir="results/agent_output",
)
```

The agent passes native OpenAI-compatible function definitions to the model and
expects exactly one `assistant.tool_calls` entry per agent round. The endpoint must
have native tool-call parsing enabled; XML-style `<tool>` responses are not
supported.

For Qwen3 reasoning models served through vLLM, disable thinking while the server
parses function calls by adding this to the YAML `llm` section:

```yaml
extra_body:
  chat_template_kwargs:
    enable_thinking: false
```

## LLM protocol configuration

For an OpenAI-compatible provider using the Responses API, configure the batch
entry in `mas3k_semantic_config.yaml` with:

```yaml
llm:
  provider: aether
  model: gpt-6-astra
  base_url: https://aether.bcbc.cc.cd/v1
  api_key_env: SAM3_AGENT_API_KEY
  wire_api: responses
  reasoning_effort: high
  store: false
  max_tokens: 16384
  extra_body: {}
```

Keep the provider's real model ID; `latest-model-name` in a template is a
placeholder. Use a plain URL, not a Markdown link. Existing configured credentials
can still be used; no Codex login files are required. `wire_api` defaults to
`chat` for existing configurations. Responses requests map `max_tokens` to
`max_output_tokens`, use `reasoning.effort`, and convert image inputs, function
definitions, and tool outputs to the Responses format. Encrypted reasoning and
function-call items are replayed with their matching call IDs in the next turn.
`store: false` requests no server-side response storage; local run artifacts are
still written. It does not guarantee a third-party provider's retention policy.

These YAML settings apply to `run_agent.py`; Codex's TOML keys such as
`network_access` and `requires_openai_auth` are not agent configuration fields.
Use the existing API key for Bearer authentication. Remove vLLM-specific
`chat_template_kwargs` when using this Responses setup. Changing the API protocol
does not fix DNS, TCP, or TLS connectivity failures.
The protocol mapping follows the
[official Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses).

## Recognition and segmentation

Stage A uses the original image and vocabulary to call `declare_categories`.
Stage B receives the recognized categories, evidence and suggested SAM3
phrases. It can correct labels or find additional categories in the vocabulary.
The model supplies the actual SAM3 phrases. For example, a MAS3K mask can be
segmented with `hermit crab` and labeled `Pagurian`.

## Batch decisions and memory

Stage B exposes `advance_segmentation` and, once candidates exist,
`inspect_masks`. Each response chooses exactly one native tool.
`advance_segmentation` reviews existing masks and submits one text prompt plus
up to four pixel-space `[x1, y1, x2, y2]` boxes, or finishes the task. SAM tasks
run sequentially on the same resident model; the next LLM request reviews all
their results together. The first segmentation request includes the original image and recognition summary.
Ordinary later requests contain the original and one overview (longest edge at
most 1280), together with the current text summary. Pending candidates do not
automatically generate or send close-ups, regardless of their number.

The model can review directly from the original and overview. When boundaries,
occlusion, overlap, or differences between candidates remain unclear, it can
choose `inspect_masks` with one to four unique, existing mask IDs presented in
the current summary. This tool generates only those candidates' close-ups; it
does not run SAM, make inner LLM requests, or change review states. The next
request contains three images: the original, the overview, and a single labeled
2x2 close-up page. `inspection_mask_ids` lists the supplied close-ups in the
requested order. Inspection uses the normal LLM request budget and is optional.

Each selected candidate retains the existing original-crop/mask-overlay
composite. Only composites whose longest edge is below 512 are enlarged
proportionally to 512 using LANCZOS; all others keep their pixel dimensions,
including narrow crops with one edge below 512. Page columns and rows adapt to
these sizes, with white padding and empty slots. Captions identify mask ID,
branch, status, and score. The page is never resized after composition, so its
dimensions and total pixel count vary. All box coordinates continue to refer
to original image pixels.

A successful inspection replaces the previous close-up page. A successful
`advance_segmentation` clears close-ups; an invalid call preserves the last
valid views. Round images are saved as `round_XXX_overview.png` and, only for
inspection rounds, `round_XXX_closeups_001.png`; round request JSON records the
actual paths. Inspection events are included in the memory log. Historical run
artifacts are left unchanged.

```yaml
agent:
  max_generations: 20
  max_box_tasks_per_round: 4
  debug: false
  verbose: false
```

Both entry points accept `--max-box-tasks-per-round`. Python callers can pass
`max_box_tasks_per_round=4` to `run_single_image_inference` or `agent_inference`.
Use `Sam3Tool(enable_inst_interactivity=True)` for the Python API. The CLI enables
this automatically. One model instance serves all images in a batch. An empty
batch skips model loading. Compatible semantic results are skipped on reruns.
Use a separate output directory for each dataset and experiment. A binary-only
`pred.json` triggers an error to preserve the earlier results.

To run four image agents on one GPU, use:

```bash
python run_agent.py --config mas3k_semantic_config.yaml --gpu 0 --agent-processes 4
```

Each batch runs in one Python process. The existing `agent.agent_processes`
YAML setting and `--agent-processes` flag set the maximum number of image
threads (default 1). The CLI flag takes precedence. Each thread can wait for
its own LLM response while other images progress. Images with the same output
stem run in sequence, and the main thread writes the summary as images finish.

A dedicated thread loads SAM3 on demand and handles text and box requests in
queue order. SAM timings include queue wait. Network retry rounds reuse the
same threads and model. Increasing the number of image threads increases LLM
concurrency while GPU segmentation stays serial.

For SUIM, an `advance_segmentation` call can use the following arguments.

```json
{
  "review": {"accept": [], "reject": [], "replace": []},
  "text_prompt": "fish",
  "text_category": "Fish and vertebrates",
  "boxes": [{"box": [100, 120, 350, 380], "category": "Fish and vertebrates"}],
  "finish": false,
  "finish_reason": null
}
```

To inspect selected candidates, call `inspect_masks` in a separate turn:

```json
{"mask_ids": ["m1", "m3"]}
```

The list must contain one to four unique IDs from the current summary. Empty,
duplicate, unknown, or unpresented IDs return correctable tool feedback without
replacing the valid views. The old `advance_segmentation.inspect_mask_ids`
argument is no longer supported.

`review.accept` and `review.reject` contain objects with `mask_id` and a short
`reason`. Acceptances also require a canonical `category`. Each replacement
contains `old_mask_ids`, `new_mask_ids`, `category` and `reason`.
IDs such as `m1` stay stable throughout an image. All review operations and task
arguments are validated before anything executes. New candidates start pending;
only accepted masks enter the final binary union. Explicit replacement removes
old masks from that union. Rejected or superseded masks must be inspected before
reconsideration. Exact requests are reused within their branch; there is no
cross-branch mask matching or IoU-based deduplication.

The prompt asks the model to compare text and box candidates for the same subject
using visible coverage and background leakage. Scores, source branch, mask size,
and fine-grained species disagreements alone do not decide acceptance. Each
review reason identifies observable evidence such as location, missing body
parts, extra background, or a difference from a retained candidate. A useful
but incomplete foreground mask is retained while a correction is generated;
`review.replace` removes it only after a better result is available. Candidates
with unresolved subject identity may stay pending while recovery continues.

Retries address specific remaining problems: an uncovered subject, visibly
truncated or merged masks, substantial background leakage, or an unresolved
candidate conflict. The model first uses the original image and overview,
plus any supplied close-ups, then submits a changed phrase or corrective box
through `advance_segmentation`, or chooses `inspect_masks` for needed close-up
evidence if the problem remains and budget allows review. Empty
text results alone do not require a retry when box masks already cover the
subjects reliably. Existing close-ups and cached requests should not be repeated.

To finish, set `finish=true` and `finish_reason="complete"`. Set both
`text_prompt` and `text_category` to null and submit an empty `boxes` array.
Review all pending masks and accept at least one mask with a canonical label.
The final review can accompany the finish call.

`remaining_llm_requests` includes the current request. New segmentation or
inspection normally needs another request to review its results. With little
budget left, the model prioritizes retaining valid existing masks; unresolved
material problems must not be reported as successful completion. The existing
runner exports accepted partial results when the budget expires.

Each image writes a current `memory/state.json` and an append-only
`memory/events.jsonl`. Full per-run artifacts live under `memory/runs/<run_id>/`:
state, events, attempts, raw LLM responses, round input JSON and labeled overviews/close-up pages.
Retrying an incomplete image preserves its previous run. This is an audit trail,
not automatic checkpoint recovery.

Successful runs write `pred.json`, `pred.png`, `history.json`, `pred_semantic.png`, and a binary mask
(`pred_mask.png` locally unless a final mask directory was supplied). Budget
exhaustion or a fatal runtime failure exports only accepted masks as
`partial_pred.json`, `partial_pred.png`, `partial_history.json`, `partial_semantic.png` and
`partial_mask.png`. Partial runs never create the success marker `pred.json` or
write into the final mask directory, and therefore can be retried. The batch
summary records explicit success/partial/error status, request counts and timing.

Timing fields separate startup, LLM requests, text/box tool calls, board rendering,
and memory storage. Text/box wall times include their original artifact writing
and synchronize CUDA work; they are not GPU-kernel-only measurements. `total_seconds`
measures the agent loop including preparation; the batch summary's elapsed time
also includes final export. No latency or accuracy improvement is asserted without
a real-model evaluation. Binary labels are never passed to the agent.

For prompt comparisons, use the same model, inference settings, and request
budget with separate output directories. Measure GT IoU, missed foreground,
extra foreground, rejected useful candidates, actual segmentation attempts, LLM
requests, and elapsed time; more rounds alone are not an improvement. GT and
`SAM3_Box_Mask` belong only to offline evaluation. A GT-box result below 0.90
does not by itself show that an agent result is near the achievable reference;
compare their actual IoU gap before deprioritizing boundary refinement.

The implementation specification is in
[the batch segmentation memory plan](docs/batch_segmentation_memory_plan.md).
Automated checks and single-image integration results are recorded in
[the validation notes](docs/batch_memory_validation.md).

## Closed-set semantic segmentation

Both batch launchers default to `mas3k_semantic_config.yaml`. Use `--config`
to select another YAML file. The local roots are `dataset/MAS3K_new`,
`dataset/AquaOV255`, `dataset/SUIM_merged` and `dataset/USIS10K`. All run
outputs go under `results/` by default.

Choose a run configuration from the table. Each one selects a registered
dataset through `dataset.type`, `dataset.root` and `dataset.split`. The image
and annotation paths below are relative to the dataset root.

| Configuration | Split | Images | Labels | Foreground classes |
| --- | --- | --- | --- | --- |
| `aquaov255_semantic_config.yaml` | `all` | `images/*.jpg` | `masks/*.png` | 254 |
| `mas3k_semantic_config.yaml` | `test` | `test/Image/MAS_*.jpg` | `test/binary_label/*.png` | 37 |
| `mas3k_semantic_config.yaml` | `train` | `train/Image/MAS_*.jpg` | `train/Mask/*.png` | 37 |
| `suim_semantic_config.yaml` | `train_val` | `TEST/images/*.jpg` | `TEST/masks/*.bmp` | 7 |
| `usis10k_semantic_config.yaml` | `val_test` | `val/*.jpg` then `test/*.jpg` | `multi_class_annotations/multi_class_{val,test}_annotations.json` | 7 |
| `usis10k_semantic_config.yaml` | `train` | `train/*.jpg` | `multi_class_annotations/multi_class_train_annotations.json` | 7 |

USIS10K defaults to `val_test` for a combined training set of 3,190 images.
The loader sorts the 1,594 validation images and 1,596 test images separately,
then concatenates them before slicing or sharding. The files stay in place.
Set `dataset.split` to `train` for the original 7,442 training images.
The original `val` and `test` splits are also available individually. Both
overlap the combined training set, so neither provides independent evaluation
after training on `val_test`.

To check the combined count without loading models, run
`python run_mas3k_multi_gpu.py --config usis10k_semantic_config.yaml --gpus 0 --dry-run`.
Use `python run_agent.py --config usis10k_semantic_config.yaml` for batch inference.

The merged SUIM directory contains 1,635 images. The YAML overrides
`input.image_dir` and `evaluation.gt_dir` while retaining the 1,488-image
`train_val` manifest. Changing the split to `test` would enumerate the
entire merged directory. Use a separate test image list for the original
110-image benchmark.

With a `dataset` section, batch inference and evaluation both resolve relative
configuration paths from the YAML directory. Explicit `input.image_dir`,
`input.pattern` and `evaluation.gt_dir` override the registered layout.
An explicit `input.image_list` takes precedence over directory enumeration
and split manifests. Each line is an absolute path or a path relative to the
configuration directory. Missing labels and size mismatches raise errors.
When migrating an older run YAML, remove the top-level `task`, `prompt` and
`vocabulary` sections. Set `dataset.type` and `dataset.root`, and optionally
`dataset.split`. Use `dataset.vocabulary_path` to override descriptions and
SAM3 phrases with a YAML file that preserves the registered class order.
The single-image Python functions require a `vocabulary` keyword argument.
Remove the former initial text prompt and mode arguments.

Run a configuration check, a two-image inference and the matching offline
evaluation from the repository directory. Only the inference step requires
SAM3 and API access.

```bash
python run_agent.py --config suim_semantic_config.yaml --limit 0
python run_agent.py --config suim_semantic_config.yaml --limit 2
python -m sam3_agent.semantic_eval --config suim_semantic_config.yaml --limit 2
```

The multi-GPU launcher uses the same inputs and slices them before sharding.
Use `python run_mas3k_multi_gpu.py --config suim_semantic_config.yaml --dry-run`
to inspect the shard lists and worker commands.

### Label conventions and evaluation

* **AquaOV255** uses the original 16-bit PNG indices. The local category table
  defines IDs 0 through 253. The decoder ignores background 65535 and the
  unlisted value 254. It preserves multiple categories and empty annotations.
* **MAS3K** uses the foreground of a binary mask and reads the category from
  the image filename during offline evaluation only.
* **SUIM** uses the RGB codes from `SUIM/INFO.txt`, with each channel thresholded
  at 128. Water is ignored. The seven foreground IDs follow Earth2Ocean's
  `cls_suimtrainval.txt` order. The packaged `sam3_agent/datasets/suim_train_val.txt`
  follows Earth2Ocean's `imglist_suimtrainval.txt` with local JPG extensions.
  Its 1,488 entries exclude the 37 mismatched image and mask sizes in the
  original 1,525-image split. The independent test split contains 110 images.
* **USIS10K** uses salient instances from the multi-class COCO files. Source
  IDs 1–7 map to semantic IDs 0–6 in order of `wrecks/ruins`, `fish`, `reefs`,
  `aquatic plants`, `human divers`, `robots` and `sea-floor`. The vocabulary
  follows the annotated groups, including sea turtles under `fish` and sea
  stars under `reefs`. Evaluation looks up each filename within its original
  split because image IDs restart at zero. It merges all polygons of an
  instance, gives smaller instances priority in overlaps and leaves
  unannotated pixels at 255. Inference reads only the images and vocabulary.

Stage A receives the image and vocabulary and uses `declare_categories`.
Stage B reviews SAM3 masks and assigns canonical categories. Both stages use
the registered prompt profile. Completed runs export `recognition.json`,
`pred.json`, `pred_mask.png` and `pred_semantic.png`. The semantic PNG uses
zero-based class IDs and 255 for uncovered pixels.

The primary Earth2Ocean metrics ignore GT pixels labeled 255. Additional
metrics include foreground IoU and Dice, plus a background-inclusive report
keyed by total class count, such as `with_background_8` for SUIM. Recognition
recall and precision use all valid categories per image. Image Top-1 and the
image confusion matrix use only images with one valid category. Missing
predictions count as uncovered pixels.

### Registering another dataset

Define a module in `sam3_agent/datasets/`. For shared annotation files, supply
`load_annotations(image_path, gt_dir, vocabulary)` returning the source path
and semantic array, as in `usis10k.py`. For per-image masks, a decoder receives
the opened mask, the image path and the resolved vocabulary. Return a two-dimensional
uint8 array with image dimensions, contiguous class IDs and 255 for ignored
pixels. For example, a dataset with zero-based indexed PNG masks can use
the following module.

```python
from pathlib import Path

import numpy as np
from PIL import Image

from .base import DatasetSpec, DatasetSplit
from ..vocabulary import CategoryEntry, ClosedSetVocabulary


def decode_mask(mask: Image.Image, image: Path, vocabulary: ClosedSetVocabulary) -> np.ndarray:
    '''读取零起始的类别索引并保留忽略标签。'''

    return np.asarray(mask)


BUOYS = DatasetSpec(
    vocabulary=ClosedSetVocabulary(
        name="buoys",
        entries=(CategoryEntry(0, "Buoy", "Floating marker", ("buoy",)),),
        palette=((250, 160, 0),),
    ),
    splits={"val": DatasetSplit("frames", "annotations")},
    default_split="val",
    pattern="*.jpg",
    mask_suffix=".png",
    decode=decode_mask,
)
```

Import the spec and call `register_dataset(BUOYS)` in
`sam3_agent/datasets/__init__.py` so each CLI process registers it. Use
`dataset: {type: buoys, root: /path/to/buoys, split: val}` in the run YAML.
A vocabulary can also be created with `load_vocabulary_from_yaml(path)`.
The default `closed_set` prompt profile works with custom vocabularies.
A custom profile needs both `<profile>_recognition_prompt.txt` and
`<profile>_system_prompt.txt` under `sam3_agent/system_prompts/`.

The independent SGQA experiments use a registered filename label rule and
binary masks. These requirements apply only to SGQA.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The copied agent implementation retains the original SAM3 copyright and
license notices. See `LICENSE`.
