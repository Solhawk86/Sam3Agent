# SAM3 Agent

An underwater salient-object segmentation agent guided by an initial category
cue, using an externally installed SAM3 image model as an in-process tool.
It segments complete visible subjects within the relevant object group.

## Install

Install SAM3 separately, then install this project:

```bash
pip install -e /path/to/sam3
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
  --image image.jpg \
  --prompt "fish" \
  --output-dir outputs \
  --sam3-checkpoint /path/to/checkpoint.pt
```

The command writes the final JSON, rendered mask image, binary mask, agent
history, and raw LLM responses below the output directory.

## Python API

```python
from sam3_agent.inference import run_single_image_inference
from functools import partial

from sam3_agent.llm_client import send_generate_request
from sam3_agent.tools import Sam3Tool

sam_tool = Sam3Tool(
    checkpoint_path="/path/to/checkpoint.pt",
    enable_inst_interactivity=True,
)
request = partial(
    send_generate_request,
    server_url="https://example/v1",
    model="your-vision-model",
    api_key="...",
)
result = run_single_image_inference(
    image_path="image.jpg",
    text_prompt="fish",
    llm_config={"name": "vision-model"},
    send_generate_request=request,
    segmentation_tool=sam_tool,
    output_dir="outputs",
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
entry in `agent_config.yaml` with:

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

## Initial category prompts

The backend provides the initial category phrase before the first LLM request.
The model uses that phrase unchanged for its first text segmentation request,
together with boxes for reliably localized subjects. The phrase constrains the
target object group without requiring exact species identification. For example,
`Grouper` points to fish: a salient fish can remain a valid target even if the
model calls it a rockfish, while a turtle, shipwreck, or coral is outside that
query's scope. Other queries retain their own relevant object groups; a shipwreck,
coral, or tire can itself be the subject when indicated by the query.

The original image determines which objects within that scope are salient
subjects. Incidental background organisms are not automatically included, but
camouflage, low contrast, small size, occlusion, or an edge position alone does
not disqualify a subject. Later text attempts may use synonyms, common names, or
broader nouns to recover these subjects without redefining the target scope.

The MAS3K batch configuration extracts the specific category from each filename:

```yaml
prompt:
  regex: '^MAS_[^_]+_([^_]+)_(?:Cam|Com)_\d+$'
  replacement: '\1'
  underscore_replacement: ' '
  require_match: true
  normalize_class_name: false
```

For example, `MAS_Arthropod_Crab_Cam_362.jpg` supplies `Crab`, and
`MAS_MarineFish_GhostPipeFish_Cam_1.jpg` supplies `GhostPipeFish`. The regex removes
`MAS`, the broader taxonomic group, the `Cam`/`Com` scene marker, and the numeric
suffix while preserving the original category spelling and capitalization.
Keep `normalize_class_name: false` for MAS3K so compound names such as `PipeFish`
and `SeaHorse` are not split into separate words. The optional normalization
setting remains available for other configurations; enabling it splits camel-case
boundaries, lowercases the phrase, and collapses whitespace. Its default is `false`.
The system prompt receives the resulting category rather than parsing dataset
filenames or interpreting scene markers. CLI and Python API callers supply the
category phrase directly.

RMAS Excel loading remains a future backend integration. Its `big fish` and
`small fish` labels should both become `fish` during backend preprocessing;
spreadsheet interpretation is not a responsibility of the segmentation model.

## Batch decisions and memory

The agent exposes `advance_segmentation` and, once candidates exist,
`inspect_masks`. Each response chooses exactly one native tool.
`advance_segmentation` reviews existing masks and submits one text prompt plus
up to four pixel-space `[x1, y1, x2, y2]` boxes, or finishes the task. SAM tasks
run sequentially on the same resident model; the next LLM request reviews all
their results together. The first request contains only the original image.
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

The develop branch contains only this workflow. The previous text-only agent
remains on master; there is no mode switch. The seven standalone SAM adapters
remain importable, but only text and box adapters are used by this agent.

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
this automatically. Model loading and interactive-head validation finish before
the first LLM request. One model instance serves all images in a batch; an empty
input list does not load the model. Existing results in `pred.json` are skipped,
so use a separate output directory when comparing against master.

To run four image agents on one GPU, use:

```bash
python run_agent.py --gpu 0 --agent-processes 4
```

Each agent can wait for its own LLM response while other agents make progress.
One SAM3 process serves text and box requests in queue order. Per-image SAM
timings include queue wait in this mode. The parent writes the batch summary
as images finish. The default is one agent. Set `agent.agent_processes` in YAML
to change the default for a run, or override it with the CLI flag.

A complete `advance_segmentation` argument object looks like:

```json
{
  "review": {"accept": [], "reject": [], "replace": []},
  "text_prompt": "fish",
  "boxes": [{"box": [100, 120, 350, 380]}],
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
`reason`. Each replacement contains `old_mask_ids`, `new_mask_ids`, and `reason`.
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

To finish, set `finish=true` and `finish_reason` to `complete` or `no_target`, with
no new segmentation tasks. Final review may accompany this call, but
no pending candidates may remain. `complete` requires accepted masks; `no_target`
requires none. The prompt additionally requires a fresh whole-image scan,
comparison of alternatives, and resolution of material coverage or selection
problems before completion. `no_target` means the image lacks subjects within the
established scope, not that text/box segmentation failed or the species name is
uncertain. Reliable first-batch results may finish immediately; minor contour
imperfections do not force extra attempts. These are prompt instructions, not
new runtime quality checks or a mandatory minimum number of rounds.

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

Successful runs write `pred.json`, `pred.png`, `history.json`, and a binary mask
(`pred_mask.png` locally unless a final mask directory was supplied). Budget
exhaustion or a fatal runtime failure exports only accepted masks as
`partial_pred.json`, `partial_pred.png`, `partial_history.json`, and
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

## Closed-set semantic segmentation (MAS3K 37-class)

In `closed_set_semantic` mode, the agent no longer receives the ground-truth
category from the filename. Instead, it runs a two-stage pipeline:

1. **Stage A (Category Recognition)**: Sends the original image and the 37-class
   MAS3K vocabulary (`sam3_agent/vocabulary/mas3k.py`, matching Earth2Ocean's
   exact class order `0..36`) to the LLM via the required `declare_categories`
   tool. Results are saved to `recognition.json` (including an Earth2Ocean
   compatible `{"Captioning", "Objects", "Attributes"}` view).
2. **Stage B (Segmentation & Labeling)**: Runs the memory segmentation loop
   with `closed_set_system_prompt.txt` and `advance_schema_closed_set`. Free-form
   SAM3 phrases (`text_prompt`) are decoupled from canonical category labels
   (`text_category`, `boxes[].category`, `review.accept[].category`,
   `review.replace[].category`). Local paths such as `output_json` are stripped
   from all LLM-visible tool responses and summaries to prevent filename leakage.

Each completed image exports `pred.json` (with `pred_categories`,
`pred_category_ids`, `image_categories`, `recognition`), `recognition.json`,
`pred_mask.png`, `pred_semantic.png` (single-channel uint8 `0..36`, uncovered
pixels `255`), and optional `pred_semantic_color.png` / `masks/<id>_<cat>.png`.

Run a batch smoke test without loading models:

```bash
python run_agent.py --config mas3k_semantic_config.yaml --limit 0
```

Run offline evaluation under the Earth2Ocean / mmseg `IoUMetric` protocol
(plus 38-class background-penalized mIoU, class-agnostic foreground IoU/Dice,
image-level Top-1 accuracy, Stage A recognition recall, confusion matrices, and
prompt usage statistics):

```bash
python -m sam3_agent.semantic_eval --config mas3k_semantic_config.yaml
```

The implementation plan is in
[the MAS3K closed-set semantic plan](docs/mas3k_closed_set_semantic_plan.md).

## Development

```bash
pip install -e ".[dev]"
pytest
```

The copied agent implementation retains the original SAM3 copyright and
license notices. See `LICENSE`.
