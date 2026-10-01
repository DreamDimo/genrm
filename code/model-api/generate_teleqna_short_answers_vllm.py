"""
Generate short free-form TeleQnA answers with local vLLM models.

Purpose:
- Use Qwen and/or Llama to answer TeleQnA questions without showing options.
- Generate two diverse answers per model per question for manual correctness labeling.
- Keep outputs short and close to the dataset's answer style.

The script is resumable: existing successful sample answers in an output file are skipped.
"""

import argparse
import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

try:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
except ImportError:
    AutoTokenizer = None
    SamplingParams = None
    AsyncEngineArgs = None
    AsyncLLMEngine = None


DEFAULT_INPUT_FILE = "/seu_share/home/220256455/GREMA/dataset/TeleQnA/TeleQnA_test_hard_200.json"
DEFAULT_QWEN_OUTPUT_FILE = "/seu_share/home/220256455/GREMA/result/teleqna_qwen3_8b_free_answers.json"
DEFAULT_LLAMA_OUTPUT_FILE = "/seu_share/home/220256455/GREMA/result/teleqna_llama-3.1-8b-instruct_free_answers.json"

DEFAULT_QWEN_MODEL_PATH = "/seu_share/home/220256455/model/Qwen/Qwen3-8B"
DEFAULT_LLAMA_MODEL_PATH = "/seu_nvme/ogai/models/Meta-Llama-3.1-8B-Instruct"

def require_vllm_dependencies():
    missing = []
    if AutoTokenizer is None:
        missing.append("transformers")
    if SamplingParams is None or AsyncEngineArgs is None or AsyncLLMEngine is None:
        missing.append("vllm")
    if missing:
        raise RuntimeError(
            "Missing dependencies for local vLLM generation: "
            + ", ".join(sorted(set(missing)))
        )


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(data: Any, path: str):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def is_positive_label(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) == 1
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "correct", "yes"}
    return False


def resolve_option_key(question_data: Dict[str, Any], answer_key: str) -> str:
    if answer_key in question_data:
        return answer_key
    option_key_map = {
        key.lower(): key
        for key in question_data
        if key.lower().startswith("option ")
    }
    return option_key_map.get(answer_key.lower(), answer_key)


def get_ground_truth(question_data: Dict[str, Any]) -> str:
    if isinstance(question_data.get("ground_truth"), str):
        return question_data["ground_truth"].strip()

    answer = question_data.get("answer", {})
    if not isinstance(answer, dict):
        return ""

    correct_texts = []
    for key, value in answer.items():
        if is_positive_label(value):
            option_key = resolve_option_key(question_data, key)
            option_text = question_data.get(option_key, "")
            if isinstance(option_text, str) and option_text.strip():
                correct_texts.append(option_text.strip())
    return " / ".join(correct_texts)


def load_questions(input_file: str, limit: Optional[int]) -> Dict[str, Dict[str, Any]]:
    """Load either a raw TeleQnA dict or a previous {"questions": ...} wrapper."""
    data = load_json(input_file)
    if isinstance(data, dict) and isinstance(data.get("questions"), dict):
        raw_questions = data["questions"]
    elif isinstance(data, dict):
        raw_questions = data
    elif isinstance(data, list):
        raw_questions = {
            f"question {idx}": item
            for idx, item in enumerate(data)
            if isinstance(item, dict)
        }
    else:
        raise ValueError("Input file must be a JSON dict or a list of question objects.")

    questions = {}
    for question_id, item in raw_questions.items():
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            continue
        ground_truth = get_ground_truth(item)
        questions[str(question_id)] = {
            "question_id": str(question_id),
            "question": question.strip(),
            "ground_truth": ground_truth,
            "ground_truth_char_count": len(ground_truth),
        }
        if limit is not None and len(questions) >= limit:
            break

    return questions


def remove_thinking_and_tags(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<answer>(.*?)</answer>", r"\1", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```.*?```", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"^\s*(answer|final answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def fit_answer_length(text: str, max_chars: int) -> str:
    text = remove_thinking_and_tags(text)
    text = re.sub(r"\s+", " ", text).strip().strip("\"'` ")
    if not text:
        return ""

    first_line = text.splitlines()[0].strip()
    if first_line:
        text = first_line

    if len(text) <= max_chars:
        return text

    sentence_match = re.match(r"(.{1,%d}?)(?:[.;。；]|$)" % max_chars, text)
    if sentence_match and len(sentence_match.group(1).strip()) >= 8:
        return sentence_match.group(1).strip().rstrip(" ,;:.")

    for sep in [", ", " - ", " (", " / ", " "]:
        cut = text.rfind(sep, 0, max_chars + 1)
        if cut >= 8:
            return text[:cut].strip().rstrip(" ,;:.")

    return text[:max_chars].strip().rstrip(" ,;:.")


def build_messages(
        question: str,
        max_answer_chars: int,
        sample_id: int,
) -> List[Dict[str, str]]:
    """
    Build an independent prompt for each sample.

    The second sample never sees the first answer. Diversity comes from
    stochastic decoding and a naturally different prompt profile.
    """
    base_rules = (
        "You are an expert telecommunications engineer. "
        "Answer the question directly without showing reasoning. "
        "Do not include option letters, bullets, markdown, or explanations. "
        f"Return one answer phrase no longer than {max_answer_chars} characters."
    )

    if sample_id == 1:
        system_prompt = base_rules + " Prefer the standard term or shortest precise phrase."
        user_prompt = (
            f"{question}\n\n"
            f"Give the most likely correct answer as a concise phrase. "
            f"Maximum {max_answer_chars} characters."
        )
    else:
        system_prompt = (
            base_rules
            + " Use your own natural wording. If several answer forms are valid, "
            + "choose the one that best fits the question."
        )
        user_prompt = (
            f"{question}\n\n"
            "Answer independently as a concise phrase. "
            f"Maximum {max_answer_chars} characters."
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def tokenizer_has_tokens(tokenizer_obj: Any, tokens: List[str]) -> bool:
    try:
        vocab = tokenizer_obj.get_vocab()
        return all(token in vocab for token in tokens)
    except Exception:
        return False


def format_messages_without_chat_template(
        messages: List[Dict[str, str]],
        tokenizer_obj: Any,
) -> str:
    llama3_tokens = [
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]
    if tokenizer_obj is not None and tokenizer_has_tokens(tokenizer_obj, llama3_tokens):
        chunks = ["<|begin_of_text|>"]
        for message in messages:
            role = (message.get("role") or "user").strip().lower()
            if role not in {"system", "user", "assistant"}:
                role = "user"
            content = (message.get("content") or "").strip()
            if not content:
                continue
            chunks.append(
                f"<|start_header_id|>{role}<|end_header_id|>\n\n"
                f"{content}<|eot_id|>"
            )
        chunks.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(chunks)

    parts = []
    for message in messages:
        role = (message.get("role") or "user").strip().lower()
        content = (message.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"System:\n{content}")
        elif role == "assistant":
            parts.append(f"Assistant:\n{content}")
        else:
            parts.append(f"User:\n{content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


class LocalVLLMGenerator:
    def __init__(
            self,
            model_path: str,
            max_model_len: int,
            tensor_parallel_size: int,
            gpu_memory_utilization: float,
            enable_chunked_prefill: bool,
            disable_thinking: bool,
    ):
        self.model_path = model_path
        self.max_model_len = max_model_len
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enable_chunked_prefill = enable_chunked_prefill
        self.disable_thinking = disable_thinking
        self.tokenizer = None
        self.engine = None

    async def start(self):
        require_vllm_dependencies()
        print(f"Loading tokenizer: {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            use_fast=False,
            trust_remote_code=True,
        )
        print(f"Loading vLLM engine: {self.model_path}")
        engine_args = AsyncEngineArgs(
            model=self.model_path,
            tokenizer=self.model_path,
            max_model_len=self.max_model_len,
            trust_remote_code=True,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enable_chunked_prefill=self.enable_chunked_prefill,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        print("vLLM engine loaded.\n")

    async def stop(self):
        if self.engine is None:
            return
        try:
            if hasattr(self.engine, "shutdown") and callable(getattr(self.engine, "shutdown")):
                result = self.engine.shutdown()
                if asyncio.iscoroutine(result):
                    await result
            if hasattr(self.engine, "close") and callable(getattr(self.engine, "close")):
                result = self.engine.close()
                if asyncio.iscoroutine(result):
                    await result
        except Exception:
            pass
        finally:
            self.engine = None
            self.tokenizer = None

    def apply_chat_template(self, messages: List[Dict[str, str]]) -> str:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not initialized")
        if not getattr(self.tokenizer, "chat_template", None):
            return format_messages_without_chat_template(messages, self.tokenizer)

        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self.disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            try:
                return self.tokenizer.apply_chat_template(messages, **kwargs)
            except ValueError as exc:
                if "chat_template" in str(exc):
                    return format_messages_without_chat_template(messages, self.tokenizer)
                raise
        except ValueError as exc:
            if "chat_template" in str(exc):
                return format_messages_without_chat_template(messages, self.tokenizer)
            raise

    async def generate(
            self,
            messages: List[Dict[str, str]],
            temperature: float,
            top_p: float,
            top_k: int,
            presence_penalty: float,
            frequency_penalty: float,
            max_new_tokens: int,
    ) -> str:
        prompt = self.apply_chat_template(messages)
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            max_tokens=max_new_tokens,
        )
        request_id = str(uuid.uuid4())
        output_stream = self.engine.generate(prompt, sampling_params, request_id)
        final_output = None
        async for request_output in output_stream:
            final_output = request_output
        if final_output is None or not final_output.outputs:
            raise RuntimeError("vLLM returned no output")
        return final_output.outputs[0].text.strip()


def create_output_skeleton(
        model_label: str,
        model_path: str,
        args: argparse.Namespace,
        questions: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "metadata": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_label": model_label,
            "model_path": model_path,
            "input_file": args.input_file,
            "temperature": args.temperature,
            "second_temperature": args.second_temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "frequency_penalty": args.frequency_penalty,
            "samples_per_question": 2,
            "max_answer_chars": args.max_answer_chars,
            "max_new_tokens": args.max_new_tokens,
            "diversity_strategy": (
                "Both samples are independent generations. Sample 2 does not see sample 1; "
                "diversity comes from stochastic decoding and a naturally different prompt profile."
            ),
        },
        "results": {
            question_id: {
                "question_id": question_id,
                "question": item["question"],
                "ground_truth": item.get("ground_truth", ""),
                "ground_truth_char_count": item.get("ground_truth_char_count", 0),
                "answers": [],
            }
            for question_id, item in questions.items()
        },
    }


def completed_sample_ids(output_data: Dict[str, Any], question_id: str) -> set:
    result = output_data.get("results", {}).get(question_id, {})
    sample_ids = set()
    for answer in result.get("answers", []):
        if answer.get("error") is None and answer.get("answer"):
            sample_ids.add(answer.get("sample_id"))
    return sample_ids


def upsert_answer(output_data: Dict[str, Any], question_id: str, answer_item: Dict[str, Any]):
    answers = output_data["results"][question_id].setdefault("answers", [])
    sample_id = answer_item["sample_id"]
    for idx, existing in enumerate(answers):
        if existing.get("sample_id") == sample_id:
            answers[idx] = answer_item
            break
    else:
        answers.append(answer_item)
    answers.sort(key=lambda item: item.get("sample_id", 0))


async def generate_one_sample(
        generator: LocalVLLMGenerator,
        question_id: str,
        question: str,
        sample_id: int,
        args: argparse.Namespace,
        semaphore: asyncio.Semaphore,
) -> Tuple[str, Dict[str, Any]]:
    async with semaphore:
        try:
            temperature = args.temperature if sample_id == 1 else args.second_temperature
            messages = build_messages(
                question=question,
                max_answer_chars=args.max_answer_chars,
                sample_id=sample_id,
            )
            raw_response = await generator.generate(
                messages=messages,
                temperature=temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                presence_penalty=args.presence_penalty,
                frequency_penalty=args.frequency_penalty,
                max_new_tokens=args.max_new_tokens,
            )
            answer = fit_answer_length(raw_response, args.max_answer_chars)
            return question_id, {
                "sample_id": sample_id,
                "prompt_profile": "direct" if sample_id == 1 else "independent",
                "temperature": temperature,
                "answer": answer,
                "char_count": len(answer),
                "raw_response": raw_response,
                "error": None,
            }
        except Exception as exc:
            return question_id, {
                "sample_id": sample_id,
                "prompt_profile": "direct" if sample_id == 1 else "independent",
                "temperature": args.temperature if sample_id == 1 else args.second_temperature,
                "answer": "",
                "char_count": 0,
                "raw_response": "",
                "error": str(exc),
            }


async def generate_question_answers(
        generator: LocalVLLMGenerator,
        question_id: str,
        question: str,
        output_data: Dict[str, Any],
        args: argparse.Namespace,
        semaphore: asyncio.Semaphore,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Generate missing samples for one question. Samples are independent:
    sample 2 never receives sample 1 as context.
    """
    generated = []
    done = completed_sample_ids(output_data, question_id)

    sample_tasks = [
        generate_one_sample(generator, question_id, question, sample_id, args, semaphore)
        for sample_id in (1, 2)
        if sample_id not in done
    ]
    if sample_tasks:
        sample_results = await asyncio.gather(*sample_tasks)
        generated.extend(item for _, item in sample_results)

    return question_id, generated


async def run_model(
        model_label: str,
        model_path: str,
        output_file: str,
        questions: Dict[str, Dict[str, Any]],
        args: argparse.Namespace,
):
    if not model_path:
        raise ValueError(f"{model_label} model path is empty. Pass --{model_label}-model-path or set env var.")

    if os.path.exists(output_file):
        output_data = load_json(output_file)
        output_data.setdefault("results", {})
        skeleton = create_output_skeleton(model_label, model_path, args, questions)
        for question_id, result in skeleton["results"].items():
            output_data["results"].setdefault(question_id, result)
        print(f"Loaded existing {model_label} output: {output_file}")
    else:
        output_data = create_output_skeleton(model_label, model_path, args, questions)

    question_ids_to_run = [
        question_id
        for question_id in questions
        if len(completed_sample_ids(output_data, question_id)) < 2
    ]

    print("=" * 80)
    print(f"Model: {model_label}")
    print(f"Path:  {model_path}")
    print(f"Output: {output_file}")
    print(f"Questions: {len(questions)}")
    print(f"Questions still needing answers: {len(question_ids_to_run)}")
    print("=" * 80)

    if not question_ids_to_run:
        save_json_atomic(output_data, output_file)
        print(f"{model_label}: all requested answers already exist.\n")
        return

    generator = LocalVLLMGenerator(
        model_path=model_path,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_chunked_prefill=not args.disable_chunked_prefill,
        disable_thinking=not args.enable_thinking,
    )

    start_time = time.time()
    processed = 0
    errors = 0
    semaphore = asyncio.Semaphore(args.max_concurrent_requests)

    try:
        await generator.start()
        coroutines = [
            generate_question_answers(
                generator=generator,
                question_id=question_id,
                question=questions[question_id]["question"],
                output_data=output_data,
                args=args,
                semaphore=semaphore,
            )
            for question_id in question_ids_to_run
        ]

        for coro in asyncio.as_completed(coroutines):
            question_id, answer_items = await coro
            processed += 1
            for answer_item in answer_items:
                if answer_item.get("error"):
                    errors += 1
                upsert_answer(output_data, question_id, answer_item)

            if processed % args.save_every == 0 or processed == len(question_ids_to_run):
                save_json_atomic(output_data, output_file)
                elapsed = time.time() - start_time
                avg = elapsed / processed if processed else 0
                remaining = (len(question_ids_to_run) - processed) * avg
                print(
                    f"{model_label}: {processed}/{len(question_ids_to_run)} questions done, "
                    f"errors={errors}, avg={avg:.2f}s/q, remaining={remaining / 60:.1f}min"
                )
    finally:
        await generator.stop()

    save_json_atomic(output_data, output_file)
    print(f"{model_label}: saved to {output_file}\n")


def parse_models(models_arg: str) -> List[str]:
    models = [item.strip().lower() for item in models_arg.split(",") if item.strip()]
    valid = {"qwen", "llama"}
    invalid = [item for item in models if item not in valid]
    if invalid:
        raise ValueError(f"Invalid model label(s): {invalid}. Valid labels: qwen,llama")
    return models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate two diverse short TeleQnA answers per model with local vLLM."
    )
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--limit", type=int, default=None, help="Optional number of questions to run for a quick test.")

    parser.add_argument("--models", default="qwen,llama", help="Comma-separated model labels: qwen,llama")
    parser.add_argument("--qwen-model-path", default=DEFAULT_QWEN_MODEL_PATH)
    parser.add_argument("--llama-model-path", default=DEFAULT_LLAMA_MODEL_PATH)
    parser.add_argument("--qwen-output-file", default=DEFAULT_QWEN_OUTPUT_FILE)
    parser.add_argument("--llama-output-file", default=DEFAULT_LLAMA_OUTPUT_FILE)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--second-temperature", type=float, default=1.15)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--presence-penalty", type=float, default=0.25)
    parser.add_argument("--frequency-penalty", type=float, default=0.1)
    parser.add_argument("--max-answer-chars", type=int, default=80)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-concurrent-requests", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=20)

    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--disable-chunked-prefill", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true", help="Do not pass enable_thinking=False to Qwen-style chat templates.")
    return parser.parse_args()


async def main():
    args = parse_args()

    print(f"Loading questions from {args.input_file}")
    questions = load_questions(args.input_file, args.limit)
    print(f"Loaded {len(questions)} questions")
    if not questions:
        raise ValueError("No valid questions found in input file.")

    model_specs = {
        "qwen": (args.qwen_model_path, args.qwen_output_file),
        "llama": (args.llama_model_path, args.llama_output_file),
    }
    for model_label in parse_models(args.models):
        model_path, output_file = model_specs[model_label]
        await run_model(model_label, model_path, output_file, questions, args)


if __name__ == "__main__":
    asyncio.run(main())
