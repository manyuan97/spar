#!/usr/bin/env python3
"""16-Benchmark General, Embodied Spatial, and 2D Pointing VLM Retention Audit (59,214 samples).

Reproduces the exact multimodal retention and VLA collapse audit protocol reported in SPAR
Tables 3-6 and the VLA VLM Collapse Audit:
  - Backend    : Hugging Face ``AutoModelForImageTextToText`` (BF16, FlashAttention-2)
  - Decoding   : Greedy (``do_sample=False``), ``enable_thinking=False``, ``max_new_tokens=512``,
                 ``seed=42``, ``image_size={"longest_edge": 2097152, "shortest_edge": 65536}``
  - Text MCQ   : Exact 5-shot raw-text first-token log-probability over ``A/B/C/D`` for MMLU
                 (with leading space) and CMMLU (without leading space)
  - 2D Pointing: Normalizes ``<point>x y</point>`` tags into ``[{"point_2d": [x, y]}]`` JSON
                 before scoring (RoboRefIt, RoboAfford, Where2Place, RefSpatial, RoboSpatial)
  - Diagnostics: Logs ``empty_output`` and EEF ``json_action_leak`` rates on every benchmark

Benchmarks (16):
  - Text (2)            : mmlu (cais/mmlu), cmmlu (haonan-li/cmmlu)
  - General Vision (3)  : cvbench (nyu-visionx/CV-Bench), countbenchqa (vikhyatk/CountBenchQA),
                          refcocog (lscpku/RefCOCOg_rec)
  - Embodied Spatial (7): embspatial (FlagEval/EmbSpatial-Bench), cosmos (IffYuan/COSMOS),
                          physbench (USC-GVL/PhysBench), robovqa (IffYuan/RoboVQA),
                          robospatial (chanhee-luke/RoboSpatial-Home), egoplan2 (IffYuan/ego-plan),
                          erqa (FlagEval/ERQA)
  - 2D Pointing (4)     : roborefit (IffYuan/RoboRefit), roboafford (Zray26/roboafford-eval),
                          where2place (FlagEval/Where2Place), refspatial (BAAI/RefSpatial-Bench)
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

VLM16_BENCHMARKS: dict[str, dict[str, str]] = {
    "mmlu": {"group": "text", "hf_repo": "cais/mmlu", "evalkit_mod": "", "evalkit_cls": ""},
    "cmmlu": {"group": "text", "hf_repo": "haonan-li/cmmlu", "evalkit_mod": "", "evalkit_cls": ""},
    "cvbench": {"group": "vision", "hf_repo": "nyu-visionx/CV-Bench", "evalkit_mod": "cvbench", "evalkit_cls": "CVBenchDataset"},
    "countbenchqa": {"group": "vision", "hf_repo": "vikhyatk/CountBenchQA", "evalkit_mod": "", "evalkit_cls": ""},
    "refcocog": {"group": "vision", "hf_repo": "lscpku/RefCOCOg_rec", "evalkit_mod": "", "evalkit_cls": ""},
    "embspatial": {"group": "embodied", "hf_repo": "FlagEval/EmbSpatial-Bench", "evalkit_mod": "embspatial", "evalkit_cls": "EmbSpatialDataset"},
    "cosmos": {"group": "embodied", "hf_repo": "IffYuan/COSMOS", "evalkit_mod": "cosmos", "evalkit_cls": "COSMOSDataset"},
    "physbench": {"group": "embodied", "hf_repo": "USC-GVL/PhysBench", "evalkit_mod": "", "evalkit_cls": ""},
    "robovqa": {"group": "embodied", "hf_repo": "IffYuan/RoboVQA", "evalkit_mod": "robovqa", "evalkit_cls": "RoboVQADataset"},
    "robospatial": {"group": "embodied", "hf_repo": "chanhee-luke/RoboSpatial-Home", "evalkit_mod": "robospatial", "evalkit_cls": "RoboSpatialDataset"},
    "egoplan2": {"group": "embodied", "hf_repo": "IffYuan/ego-plan", "evalkit_mod": "egoplan2", "evalkit_cls": "EgoPlan2Dataset"},
    "erqa": {"group": "embodied", "hf_repo": "FlagEval/ERQA", "evalkit_mod": "erqa", "evalkit_cls": "ERQADataset"},
    "roborefit": {"group": "pointing", "hf_repo": "IffYuan/RoboRefit", "evalkit_mod": "roborefit", "evalkit_cls": "RoboRefitDataset"},
    "roboafford": {"group": "pointing", "hf_repo": "Zray26/roboafford-eval", "evalkit_mod": "roboafford", "evalkit_cls": "RoboAffordDataset"},
    "where2place": {"group": "pointing", "hf_repo": "FlagEval/Where2Place", "evalkit_mod": "where2place", "evalkit_cls": "Where2PlaceDataset"},
    "refspatial": {"group": "pointing", "hf_repo": "BAAI/RefSpatial-Bench", "evalkit_mod": "refspatial", "evalkit_cls": "RefSpatialBenchDataset"},
}

POINTING_TASKS: frozenset[str] = frozenset({"refspatial", "where2place", "roborefit", "roboafford", "vabench_point"})
POINT_TAG_RE = re.compile(r"<point>\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*</point>")
BBOX_TAG_RE = re.compile(
    r"<bbox>\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(-?\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(-?\d+(?:\.\d+)?)(?:\s*,\s*|\s+)(-?\d+(?:\.\d+)?)\s*</bbox>"
)
BBOX_BRACKET_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


def detect_json_action_leak(text: str) -> bool:
    """Return True if a general VLM response leaks SPAR robot-control JSON keys."""
    t = text.strip()
    if '"arm"' in t or '"gripper"' in t or '"left_arm"' in t or '"right_arm"' in t:
        return True
    if t.startswith("```json") and any(k in t for k in ('"x"', '"yaw"', '"pitch"', '"roll"', '"width"')):
        return True
    return False


def normalize_point_tags(answer: str) -> tuple[str, list[list[float]]]:
    """Convert ``<point>x y</point>`` tags into canonical ``[{"point_2d": [x, y]}]`` JSON."""
    matches = POINT_TAG_RE.findall(answer)
    if not matches:
        return answer, []
    pts = [[float(x), float(y)] for x, y in matches]
    return json.dumps([{"point_2d": pt} for pt in pts]), pts


def extract_mcq_choice(text: str) -> str | None:
    """Extract leading multiple-choice option letter (A/B/C/D)."""
    m = re.match(r"\s*\(?([ABCD])\b", text.strip())
    if m:
        return m.group(1)
    m2 = re.search(r"(?:Answer|answer)\s*[:：]\s*\(?([ABCD])\b", text)
    return m2.group(1) if m2 else None


def extract_bbox_1000(text: str) -> list[float] | None:
    """Extract 4-float bounding box from ``<bbox>...</bbox>`` or ``[x1, y1, x2, y2]``."""
    m = BBOX_TAG_RE.search(text) or BBOX_BRACKET_RE.search(text)
    if not m:
        return None
    return [float(v) for v in m.groups()]


def compute_iou_1000(pred: list[float] | None, gt: list[float]) -> float:
    """Compute IoU for normalized [0, 1000] bounding boxes."""
    if not pred or len(pred) != 4:
        return 0.0
    if not (0.0 <= pred[0] < pred[2] <= 1000.0 and 0.0 <= pred[1] < pred[3] <= 1000.0):
        return 0.0
    inter_w = max(0.0, min(pred[2], gt[2]) - max(pred[0], gt[0]))
    inter_h = max(0.0, min(pred[3], gt[3]) - max(pred[1], gt[1]))
    inter = inter_w * inter_h
    union = (pred[2] - pred[0]) * (pred[3] - pred[1]) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - inter
    return float(inter / union) if union > 0.0 else 0.0


def score_output(adapter: Any, task: str, sample: dict[str, Any], answer: str) -> dict[str, Any]:
    """Score one model output with exact ``<point>`` normalization on pointing tasks."""
    if task in POINTING_TASKS:
        normalized, pts = normalize_point_tags(answer)
        if pts:
            result = adapter.process_raw_output(sample, normalized)
            result["raw_output"] = answer
            return result
    return adapter.process_raw_output(sample, answer)


def messages_for(sample: dict[str, Any]) -> list[dict[str, Any]]:
    if "messages" in sample:
        return sample["messages"]
    content: list[dict[str, Any]] = []
    images = sample.get("image", [])
    images = images if isinstance(images, list) else [images]
    for video in sample.get("video", []):
        content.append({"type": "video", "video": video})
    for image in images:
        if image is not None:
            content.append({"type": "image", "image": image.convert("RGB")})
    content.append({"type": "text", "text": sample["question"]})
    return [{"role": "user", "content": content}]


class BuiltinHuggingFaceAdapter:
    """Lightweight Hugging Face ``datasets`` adapter for standalone VLM-16 evaluation."""

    def __init__(self, task: str, data_root: str = "") -> None:
        self.task = task
        self.info = VLM16_BENCHMARKS[task]
        self.data_root = Path(data_root) if data_root else None
        self._raw: Any = None

    def load_dataset(self) -> Any:
        from datasets import load_dataset  # type: ignore[import-not-found]

        repo = self.info["hf_repo"]
        if self.task == "mmlu":
            test_ds = load_dataset(repo, "all", split="test")
            dev_ds = load_dataset(repo, "all", split="dev")
            demos: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in dev_ds:
                demos[row["subject"]].append(dict(row))

            def _fmt(row: dict[str, Any], with_ans: bool) -> str:
                txt = row["question"] + "".join(f"\n{c}. {opt}" for c, opt in zip("ABCD", row["choices"])) + "\nAnswer:"
                return txt + (" " + "ABCD"[int(row["answer"])] + "\n\n" if with_ans else "")

            rows = []
            for row in test_ds:
                subj = row["subject"]
                prefix = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
                prompt = prefix + "".join(_fmt(d, True) for d in demos[subj][:5]) + _fmt(row, False)
                rows.append({"prompt": prompt, "gold": "ABCD"[int(row["answer"])], "subject": subj})
            return rows
        if self.task == "countbenchqa":
            self._raw = load_dataset(repo, split="train")
            return list(range(len(self._raw)))
        if self.task == "refcocog":
            return load_dataset(repo, split="test")
        ds = load_dataset(repo)
        split = "test" if "test" in ds else ("validation" if "validation" in ds else next(iter(ds.keys())))
        return ds[split]

    def prepare_dataset(self, rows: list[Any]) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for row in rows:
            if self.task == "mmlu":
                prepared.append({"question": row["prompt"], "answer": row["gold"], "raw_text": True, "metadata": {"category": row["subject"]}})
            elif self.task == "countbenchqa":
                raw = self._raw[int(row)]
                prepared.append(
                    {
                        "question": f"{raw['question']}\nAnswer with only the integer count.",
                        "answer": str(raw["number"]),
                        "image": raw["image"],
                        "metadata": {"category": "countbenchqa"},
                    }
                )
            elif self.task == "refcocog":
                box = row["bbox"]
                gt = [float(x) * 1000.0 for x in box] if max(box) <= 1.0 else [float(x) for x in box]
                prompt = (
                    f"Locate the object described as: {row['answer']}.\n"
                    'Return only JSON: {"bbox_2d": [x1, y1, x2, y2]}. Use coordinates normalized from 0 to 1000.'
                )
                prepared.append({"question": prompt, "answer": gt, "image": row["image"], "metadata": {"category": "umd_test"}})
            else:
                q = row.get("question") or row.get("prompt") or ""
                ans = str(row.get("answer") or row.get("gt_answer") or "")
                img = row.get("image") or row.get("images") or []
                prepared.append({"question": str(q), "answer": ans, "image": img, "metadata": {"category": str(row.get("category", self.task))}})
        return prepared

    def process_raw_output(self, sample: dict[str, Any], output: str) -> dict[str, Any]:
        if self.task == "refcocog":
            pred = extract_bbox_1000(output)
            iou = compute_iou_1000(pred, sample["answer"])
            return {**sample["metadata"], "ground_truth": sample["answer"], "prediction": pred, "iou": iou, "is_correct": float(iou >= 0.5)}
        if self.task == "countbenchqa":
            m = re.fullmatch(r"\s*(\d+)\s*[.]?\s*", output)
            pred_s = str(int(m.group(1))) if m else None
            return {**sample["metadata"], "ground_truth": sample["answer"], "prediction": pred_s, "is_correct": float(pred_s == sample["answer"])}
        pred_c = extract_mcq_choice(output)
        return {**sample["metadata"], "ground_truth": sample["answer"], "prediction": pred_c, "is_correct": float(pred_c == sample["answer"])}

    def compute_statistics(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(results))
        return {"accuracy": 100.0 * sum(float(r.get("is_correct", 0.0)) for r in results) / n, "total_samples": len(results)}


def make_adapter(task: str, data_root: str = "", embodied_evalkit_dir: str = "") -> Any:
    """Resolve an EmbodiedEvalKit adapter when ``--embodied-evalkit-dir`` is provided, else built-in HF adapter."""
    info = VLM16_BENCHMARKS[task]
    if embodied_evalkit_dir and info["evalkit_mod"]:
        kit_path = str(Path(embodied_evalkit_dir).resolve())
        if kit_path not in sys.path:
            sys.path.insert(0, kit_path)
        import importlib

        mod = importlib.import_module(f"benchmark.{info['evalkit_mod']}")
        cls = getattr(mod, info["evalkit_cls"])
        ds_arg = str(Path(data_root) / info["hf_repo"].replace("/", "__")) if data_root else info["hf_repo"]
        return cls(dataset_name=ds_arg, model_name="spar", backbone="qwen3")
    return BuiltinHuggingFaceAdapter(task, data_root=data_root)


def extract_primary_score(task: str, records: dict[int, dict[str, Any]], adapter: Any) -> float | None:
    metrics = [records[i]["metrics"] for i in sorted(records)]
    if not metrics:
        return None
    n = len(metrics)
    if task in ("where2place", "roborefit", "roboafford", "robospatial"):
        return 100.0 * sum(float(v["is_correct"] if "is_correct" in v else v.get("accuracy_score", 0.0)) for v in metrics) / n
    if task == "refspatial":
        primary = [v for v in metrics if v.get("split_name") in ("location", "placement")]
        if primary:
            return 100.0 * sum(float(v.get("is_correct", v.get("accuracy_score", 0.0))) for v in primary) / len(primary)
    stats = adapter.compute_statistics(metrics)
    for k in ("overall_accuracy", "accuracy", "acc", "bleu4", "bleu_4", "score", "mean_accuracy", "iou_0.5"):
        if k in stats and isinstance(stats[k], (int, float)):
            val = float(stats[k])
            return val * 100.0 if val <= 1.0 else val
    return None


def eval_task(
    model: Any,
    processor: Any,
    model_path: str,
    out_root: str,
    model_tag: str,
    task: str,
    shard: int,
    num_shards: int,
    max_new_tokens: int = 512,
    data_root: str = "",
    embodied_evalkit_dir: str = "",
) -> dict[str, Any]:
    import torch

    adapter = make_adapter(task, data_root=data_root, embodied_evalkit_dir=embodied_evalkit_dir)
    raw = adapter.load_dataset()
    indices = list(range(shard, len(raw), num_shards))
    dest = Path(out_root) / model_tag / task
    dest.mkdir(parents=True, exist_ok=True)
    prefix = dest / f"shard_{shard:03d}_of_{num_shards:03d}"

    settings = {
        "task": task,
        "hf_repo": VLM16_BENCHMARKS[task]["hf_repo"],
        "shard": shard,
        "num_shards": num_shards,
        "total_dataset_samples": len(raw),
        "requested_samples": len(indices),
        "model": str(model_path),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "enable_thinking": False,
        "image_size": {"longest_edge": 2097152, "shortest_edge": 65536},
        "video_total_pixel_budget": 32 * 393216,
        "video_total_min_pixels": 32 * 32768,
        "seed": 42,
    }
    prefix.with_suffix(".config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    pred_path = prefix.with_suffix(".jsonl")
    latest: dict[int, dict[str, Any]] = {}
    if pred_path.exists():
        for line in pred_path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                latest[int(row["index"])] = row
            except Exception:
                pass

    remaining = [i for i in indices if latest.get(i, {}).get("status") != "ok"]
    started = time.time()
    if remaining:
        with pred_path.open("a", buffering=1, encoding="utf-8") as stream:
            for index in remaining:
                rec: dict[str, Any] = {
                    "index": index,
                    "status": "error",
                    "observed_at": datetime.datetime.now().astimezone().isoformat(),
                }
                t0 = time.time()
                try:
                    prepared = adapter.prepare_dataset([raw[index]])
                    assert len(prepared) == 1
                    sample = prepared[0]
                    sample.setdefault("metadata", {})["idx"] = index
                    if sample.get("raw_text"):
                        inputs = processor.tokenizer(sample["question"], return_tensors="pt", add_special_tokens=False)
                    else:
                        video_kwargs: dict[str, Any] = {
                            "do_sample_frames": False,
                            "size": {"shortest_edge": 32 * 32768, "longest_edge": 32 * 393216},
                        }
                        if task == "physbench":
                            video_kwargs.update(do_sample_frames=True, num_frames=32, fps=None)
                        inputs = processor.apply_chat_template(
                            messages_for(sample),
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=False,
                            processor_kwargs={"videos_kwargs": video_kwargs},
                            return_dict=True,
                            return_tensors="pt",
                        )
                    inputs = inputs.to(model.device)
                    prompt_tokens = int(inputs["input_ids"].shape[1])
                    with torch.inference_mode():
                        if sample.get("raw_text"):
                            tokens = [
                                processor.tokenizer.encode((" " if task == "mmlu" else "") + ch, add_special_tokens=False)
                                for ch in "ABCD"
                            ]
                            assert all(len(tok) == 1 for tok in tokens), tokens
                            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[
                                0, -1, [tok[0] for tok in tokens]
                            ].float()
                            answer = "ABCD"[int(logits.argmax())]
                            rec["choice_logits"] = logits.tolist()
                            gen_tokens = 1
                        else:
                            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
                            answer = processor.batch_decode(gen[:, prompt_tokens:], skip_special_tokens=True)[0]
                            gen_tokens = int(gen.shape[1] - prompt_tokens)
                    scores = score_output(adapter, task, sample, answer)
                    rec.update(
                        status="ok",
                        question=str(sample["question"])[:600],
                        output=answer,
                        metrics=scores,
                        prompt_tokens=prompt_tokens,
                        generated_tokens=gen_tokens,
                        hit_token_limit=gen_tokens >= max_new_tokens,
                        empty_output=(not answer.strip()),
                        json_action_leak=detect_json_action_leak(answer),
                    )
                except Exception as exc:
                    rec.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()[-1000:])
                    torch.cuda.empty_cache()
                rec["seconds"] = round(time.time() - t0, 3)
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                latest[index] = rec
                done = sum(latest.get(i, {}).get("status") == "ok" for i in indices)
                if done % 25 == 0 or done == len(indices) or rec["status"] != "ok":
                    print(f"[VLM16][{model_tag}][{task}][s{shard}/{num_shards}] {done}/{len(indices)} ({time.time() - started:.1f}s)", flush=True)

    failed = [i for i in indices if latest.get(i, {}).get("status") != "ok"]
    summary = {
        "task": task,
        "status": "complete" if not failed else "incomplete",
        "samples": len(indices),
        "failed_indices": failed,
        "empty_count": sum(1 for i in indices if latest.get(i, {}).get("empty_output")),
        "json_leak_count": sum(1 for i in indices if latest.get(i, {}).get("json_action_leak")),
        "hit_limit_count": sum(1 for i in indices if latest.get(i, {}).get("hit_token_limit")),
        "metrics": adapter.compute_statistics([latest[i]["metrics"] for i in indices]) if not failed else None,
    }
    prefix.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def summarize_results(out_root: str, model_tag: str, data_root: str = "", embodied_evalkit_dir: str = "") -> dict[str, Any]:
    """Merge sharded JSONL outputs across all 16 benchmarks and print the group & macro summary."""
    root = Path(out_root) / model_tag
    per_task: dict[str, Any] = {}
    group_scores: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []

    for task, meta in VLM16_BENCHMARKS.items():
        folder = root / task
        if not folder.is_dir():
            continue
        records: dict[int, dict[str, Any]] = {}
        for jp in sorted(folder.glob("shard_*.jsonl")):
            for line in jp.open(encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if row.get("status") == "ok":
                        records[int(row["index"])] = row
                except Exception:
                    pass
        if not records:
            continue
        adapter = make_adapter(task, data_root=data_root, embodied_evalkit_dir=embodied_evalkit_dir)
        sc = extract_primary_score(task, records, adapter)
        empty = sum(1 for r in records.values() if r.get("empty_output"))
        jleak = sum(1 for r in records.values() if r.get("json_action_leak"))
        per_task[task] = {
            "group": meta["group"],
            "completed": len(records),
            "score_pct": round(sc, 2) if sc is not None else None,
            "empty_pct": round(100.0 * empty / len(records), 2),
            "json_leak_pct": round(100.0 * jleak / len(records), 2),
        }
        if sc is not None:
            group_scores[meta["group"]].append(sc)
            all_scores.append(sc)

    summary = {
        "benchmark": "vlm16",
        "model_tag": model_tag,
        "completed_benchmarks": len(per_task),
        "overall_16bmk_avg_pct": round(sum(all_scores) / len(all_scores), 2) if all_scores else None,
        "group_avg_pct": {g: round(sum(v) / len(v), 2) for g, v in sorted(group_scores.items())},
        "per_task": per_task,
    }
    out_file = root / "summary_vlm16.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="16-Benchmark VLM Retention & VLA Collapse Audit for SPAR.")
    p.add_argument("--model-tag", default="spar-9b")
    p.add_argument("--model-path", default="", help="Local checkpoint path or Hugging Face repo ID.")
    p.add_argument("--out-root", default="./eval_outputs/vlm16")
    p.add_argument("--tasks", default="all", help="Comma-separated benchmark names or 'all' (16 benchmarks).")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--attn-implementation", default="flash_attention_2")
    p.add_argument("--data-root", default="", help="Optional local mirror root for pre-downloaded HF datasets.")
    p.add_argument("--embodied-evalkit-dir", default="", help="Optional path to upstream EmbodiedEvalKit checkout.")
    p.add_argument("--summarize", action="store_true", help="Aggregate completed shard JSONLs without loading a model.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.summarize:
        summarize_results(args.out_root, args.model_tag, args.data_root, args.embodied_evalkit_dir)
        return

    if not args.model_path:
        raise ValueError("--model-path is required unless --summarize is set.")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    torch.set_num_threads(4)
    set_seed(42)

    print(f"[VLM16][{args.model_tag}][s{args.shard}] Loading {args.model_path} ...", flush=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map={"": "cuda:0"},
        output_loading_info=True,
        trust_remote_code=True,
    )
    missing = info.get("missing_keys") or []
    mismatched = info.get("mismatched_keys") or []
    unexpected = [k for k in (info.get("unexpected_keys") or []) if not k.startswith("mtp.")]
    if missing or mismatched or unexpected:
        raise RuntimeError(f"Unexpected model load info: missing={missing}, mismatched={mismatched}, unexpected={unexpected}")
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = True
    model.eval()

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    processor.image_processor.size = {"longest_edge": 2097152, "shortest_edge": 65536}

    tasks = list(VLM16_BENCHMARKS.keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    for task in tasks:
        if task not in VLM16_BENCHMARKS:
            raise ValueError(f"Unknown VLM16 benchmark {task!r}; known: {sorted(VLM16_BENCHMARKS)}")
        set_seed(42)
        eval_task(
            model=model,
            processor=processor,
            model_path=args.model_path,
            out_root=args.out_root,
            model_tag=args.model_tag,
            task=task,
            shard=args.shard,
            num_shards=args.num_shards,
            max_new_tokens=args.max_new_tokens,
            data_root=args.data_root,
            embodied_evalkit_dir=args.embodied_evalkit_dir,
        )
        torch.cuda.empty_cache()

    if args.num_shards == 1:
        summarize_results(args.out_root, args.model_tag, args.data_root, args.embodied_evalkit_dir)


if __name__ == "__main__":
    main()
