"""
Qwen RM Pointwise 评估脚本 - vLLM 本地引擎（无 HTTP）

功能特性:
1. Pointwise评估: 每个选项单独输入模型评估，然后汇总
2. vLLM 异步并发: 直接调用 AsyncLLMEngine，无需启动 HTTP 服务
3. 断点续存: 程序中断后可以从上次停止的地方继续
4. 实时保存: 每评估完一定数量立即保存到checkpoint文件
5. 异常处理: 单个问题出错不会影响整个评估流程

使用说明:
- 首次运行: 直接运行脚本，会创建checkpoint文件
- 中断后继续: 再次运行脚本，会自动加载checkpoint并继续评估
- 完成评估: checkpoint文件会被自动删除，最终结果保存到带时间戳的文件
"""

import asyncio
import json
import re
import os
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

from tqdm import tqdm
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm import SamplingParams
from transformers import AutoTokenizer

# ================= 1. 配置 =================
MODEL_PATH = "/seu_share/home/220256455/model/Qwen/Qwen3-8B"
# 数据集路径
DATASET_PATH = "/seu_share/home/220256455/GREMA/dataset/TeleQnA/TeleQnA_test.json"

# 并发配置
MAX_CONCURRENT_REQUESTS = 10
RETRY_ATTEMPTS = 3
RETRY_DELAY = 2
MAX_NEW_TOKENS = 2048

# vLLM 引擎配置
TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.85
MAX_MODEL_LEN = 8192

# 文件路径
model_name = os.path.basename(MODEL_PATH)
dataset_path=os.path.basename(DATASET_PATH)
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
CHECKPOINT_FILE = f"evaluation_checkpoint_{model_name}_{dataset_path}_{timestamp}.json"
OUTPUT_FILE = f"evaluation_results_pointwise_{model_name}_{dataset_path}_{timestamp}.json"

# 全局
llm_engine = None
tokenizer = None

# ================= 2. System Prompt (Pointwise模式) =================
SYSTEM_PROMPT = """You are an expert evaluator. You will evaluate whether an answer to a question is correct or incorrect. Please reason step by step, and put your final answer within \\boxed{}."""


# ================= 3. 辅助函数 =================
def extract_single_score_from_response(response: str) -> Optional[int]:
    """从模型响应中提取单个分数 (0 或 1)，优先提取 \\boxed{} 格式"""
    try:
        boxed_patterns = [
            r'\\boxed\{([01])\}',
            r'\\boxed\s*\{([01])\}',
            r'boxed\{([01])\}',
        ]

        for pattern in boxed_patterns:
            match = re.search(pattern, response)
            if match:
                return int(match.group(1))

        patterns = [
            r'"score"\s*:\s*([01])',
            r'score\s*:\s*([01])',
            r'\bscore\s*=?\s*([01])\b',
            r'\b([01])\s*\((?:Correct|Incorrect)\)',
            r'(?:Correct|Incorrect)\s*[:\-]?\s*([01])',
            r'```json\s*\{\s*"score"\s*:\s*([01])\s*\}\s*```',
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return int(match.group(1))

        response_lower = response.lower()
        if 'incorrect' in response_lower or 'wrong' in response_lower or 'false' in response_lower:
            if 'correct' not in response_lower[:response_lower.index('incorrect')] if 'incorrect' in response_lower else True:
                return 0
        if 'correct' in response_lower or 'accurate' in response_lower or 'true' in response_lower:
            return 1

        return None
    except Exception as e:
        print(f"Error extracting score: {e}")
        return None


def compare_scores(predicted_scores: Optional[Dict[str, int]], ground_truth_answer: Dict[str, int]) -> Tuple[bool, Dict[str, bool], int, int]:
    """比较预测分数和真实答案，按选项级别统计"""
    if predicted_scores is None:
        return False, {}, 0, 0

    option_correctness = {}
    total_options = len(ground_truth_answer)
    correct_options = 0
    question_correct = True

    for key in ground_truth_answer.keys():
        if key in predicted_scores and predicted_scores[key] == ground_truth_answer[key]:
            option_correctness[key] = True
            correct_options += 1
        else:
            option_correctness[key] = False
            question_correct = False

    return question_correct, option_correctness, total_options, correct_options


def build_user_prompt(question_content: str, option_text: str) -> str:
    """构建User Prompt - 只评估一个选项"""
    return f"""Score Meaning:
- Score 1: The answer is CORRECT and fully addresses the question
- Score 0: The answer is INCORRECT or does not properly address the question

#### Question
{question_content}

#### Answer to Evaluate
{option_text}"""


def compute_accuracy(results: list) -> Tuple[int, int, float]:
    n = len(results)
    if n == 0:
        return 0, 0, 0.0
    correct = sum(1 for r in results if r.get("is_correct"))
    return correct, n, correct / n


# ================= 4. vLLM 引擎管理 =================
async def initialize_engine():
    """初始化 vLLM 引擎和 tokenizer"""
    global llm_engine, tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, use_fast=False, trust_remote_code=True
    )
    print("Loading vLLM Async Engine...")
    engine_args = AsyncEngineArgs(
        model=MODEL_PATH,
        tokenizer=MODEL_PATH,
        max_model_len=MAX_MODEL_LEN,
        trust_remote_code=True,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_chunked_prefill=True,
    )
    llm_engine = AsyncLLMEngine.from_engine_args(engine_args)
    print("Engine loaded.\n")


async def shutdown_engine():
    """退出前显式关闭 vLLM 引擎"""
    global llm_engine
    if llm_engine is None:
        return
    try:
        if hasattr(llm_engine, "shutdown") and callable(getattr(llm_engine, "shutdown")):
            s = llm_engine.shutdown()
            if asyncio.iscoroutine(s):
                await s
        if hasattr(llm_engine, "close") and callable(getattr(llm_engine, "close")):
            c = llm_engine.close()
            if asyncio.iscoroutine(c):
                await c
    except Exception:
        pass
    finally:
        llm_engine = None


# ================= 5. 评估逻辑 =================
async def evaluate_single_option(
    question_content: str,
    option_text: str,
    option_number: int,
    semaphore: asyncio.Semaphore
) -> Tuple[Optional[int], str]:
    """异步评估单个选项 (Pointwise) - vLLM 本地推理"""
    async with semaphore:
        for attempt in range(RETRY_ATTEMPTS):
            try:
                user_prompt = build_user_prompt(question_content, option_text)

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ]
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )

                sampling_params = SamplingParams(
                    temperature=0,
                    top_p=1.0,
                    max_tokens=MAX_NEW_TOKENS,
                )

                request_id = str(uuid.uuid4())
                results_generator = llm_engine.generate(
                    prompt_text, sampling_params, request_id
                )

                final_output = None
                async for request_output in results_generator:
                    final_output = request_output

                response_text = final_output.outputs[0].text.strip()
                score = extract_single_score_from_response(response_text)

                return score, response_text

            except Exception as e:
                print(f"\nError evaluating option {option_number} (Attempt {attempt + 1}/{RETRY_ATTEMPTS}): {e}")
                if attempt < RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(RETRY_DELAY)
                else:
                    return None, f"Error: {str(e)}"


async def evaluate_single_question_pointwise(
    question_id: str,
    question_data: Dict[str, Any],
    semaphore: asyncio.Semaphore
) -> Dict[str, Any]:
    """异步评估单个问题 - Pointwise模式：每个选项单独评估"""
    try:
        question_content = question_data['question']

        candidate_answers = []
        for i in range(1, 10):
            option_key = f"option {i}"
            if option_key in question_data:
                candidate_answers.append(question_data[option_key])
            else:
                break

        tasks = []
        for i, option_text in enumerate(candidate_answers, 1):
            task = evaluate_single_option(question_content, option_text, i, semaphore)
            tasks.append((i, task))

        results_list = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

        predicted_scores = {}
        all_responses = []
        failed_extraction = False

        for idx, (i, _) in enumerate(tasks):
            option_key = f"option {i}"
            option_text = candidate_answers[i - 1]
            result = results_list[idx]

            if isinstance(result, Exception):
                print(f"\nError evaluating option {i} of {question_id}: {str(result)}")
                failed_extraction = True
                score = 0
                response = f"Error: {str(result)}"
            else:
                score, response = result
                if score is None:
                    failed_extraction = True
                    score = 0

            predicted_scores[option_key] = score
            all_responses.append({
                'option': option_key,
                'text': option_text[:200],
                'score': score,
                'response': response[:500]
            })

        ground_truth_answer = question_data['answer']
        question_correct, option_correctness, total_options, correct_options = compare_scores(predicted_scores, ground_truth_answer)

        return {
            'question_id': question_id,
            'predicted_scores': predicted_scores,
            'ground_truth': ground_truth_answer,
            'is_correct': question_correct,
            'option_correctness': option_correctness,
            'total_options': total_options,
            'correct_options': correct_options,
            'failed_extraction': failed_extraction,
            'all_responses': all_responses,
            'error': None
        }

    except Exception as e:
        print(f"\nError evaluating {question_id}: {str(e)}")
        ground_truth = question_data.get('answer', {})
        return {
            'question_id': question_id,
            'predicted_scores': None,
            'ground_truth': ground_truth,
            'is_correct': False,
            'option_correctness': {},
            'total_options': len(ground_truth),
            'correct_options': 0,
            'failed_extraction': True,
            'all_responses': [],
            'error': str(e)
        }


# ================= 6. 检查点与主逻辑 =================
def save_checkpoint_sync(results: list, total_count: int):
    """同步保存checkpoint"""
    try:
        question_correct_count = sum(1 for r in results if r['is_correct'])
        failed_extractions = sum(1 for r in results if r['predicted_scores'] is None)

        total_options = sum(r.get('total_options', 0) for r in results)
        correct_options = sum(r.get('correct_options', 0) for r in results)
        option_accuracy = correct_options / total_options if total_options > 0 else 0

        checkpoint_data = {
            'mode': 'pointwise',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'progress': {
                'total_questions': total_count,
                'evaluated_questions': len(results),
                'remaining_questions': total_count - len(results),
                'correct_questions': question_correct_count,
                'question_accuracy': question_correct_count / len(results) if len(results) > 0 else 0,
                'total_options': total_options,
                'correct_options': correct_options,
                'option_accuracy': option_accuracy,
                'failed_extractions': failed_extractions,
            },
            'results': results
        }

        with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"\nWarning: Failed to save checkpoint: {e}")


async def main():
    """主函数"""
    print("=" * 80)
    print("Qwen RM Pointwise Evaluation (vLLM Local Engine)")
    print("=" * 80)
    print(f"Model: {MODEL_PATH}")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Max Concurrent Requests: {MAX_CONCURRENT_REQUESTS}")
    print(f"Max New Tokens: {MAX_NEW_TOKENS}")
    print(f"Mode: Pointwise (each option evaluated separately)")
    print("=" * 80)

    try:
        await initialize_engine()

        # 加载数据集
        print(f"\nLoading dataset from {DATASET_PATH}...")
        with open(DATASET_PATH, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        total_count = len(dataset)
        print(f"Loaded {total_count} questions.")

        # 加载checkpoint（如果存在）
        results = []
        evaluated_questions = set()

        if os.path.exists(CHECKPOINT_FILE):
            print(f"\nFound checkpoint: {CHECKPOINT_FILE}")
            try:
                with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                    results = checkpoint_data.get('results', [])
                    evaluated_questions = set(r['question_id'] for r in results)
                print(f"Loaded {len(results)} previously evaluated questions.")
                correct_cur, n_cur, acc_cur = compute_accuracy(results)
                print(f"Current accuracy: {acc_cur:.4f} ({correct_cur}/{n_cur})")
            except Exception as e:
                print(f"Error loading checkpoint: {e}, starting from scratch...")
                results = []
                evaluated_questions = set()

        remaining_questions = {qid: qdata for qid, qdata in dataset.items() if qid not in evaluated_questions}
        remaining_count = len(remaining_questions)

        print(f"\nTotal: {total_count} | Already evaluated: {len(evaluated_questions)} | Remaining: {remaining_count}")

        if remaining_count == 0:
            print("\nAll questions already evaluated!")
        else:
            # 异步并发评估
            semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
            lock = asyncio.Lock()

            tasks = [
                evaluate_single_question_pointwise(qid, qdata, semaphore)
                for qid, qdata in remaining_questions.items()
            ]

            print("\nStarting concurrent evaluation...")
            pbar = tqdm(total=len(tasks), desc="Evaluating", unit="q")

            for coro in asyncio.as_completed(tasks):
                result = await coro
                async with lock:
                    results.append(result)
                    if len(results) % 10 == 0:
                        save_checkpoint_sync(results, total_count)
                    correct_cur, n_cur, acc_cur = compute_accuracy(results)
                    pbar.update(1)
                    pbar.set_postfix(acc=f"{acc_cur:.2%}", correct=correct_cur, n=n_cur)

            pbar.close()
            save_checkpoint_sync(results, total_count)

        # 最终统计
        question_correct_count = sum(1 for r in results if r['is_correct'])
        failed_extractions = sum(1 for r in results if r['predicted_scores'] is None)
        total_options = sum(r.get('total_options', 0) for r in results)
        correct_options = sum(r.get('correct_options', 0) for r in results)

        print("\n" + "=" * 80)
        print("EVALUATION COMPLETED - POINTWISE MODE")
        print("=" * 80)
        print(f"\nQuestion-Level:")
        print(f"  Total: {total_count}")
        print(f"  Correct: {question_correct_count}")
        print(f"  Accuracy: {question_correct_count}/{len(results)} ({question_correct_count / len(results) * 100:.2f}%)")
        print(f"  Failed: {failed_extractions}")

        print(f"\nOption-Level:")
        print(f"  Total: {total_options}")
        print(f"  Correct: {correct_options}")
        print(f"  Accuracy: {correct_options}/{total_options} ({correct_options / total_options * 100:.2f}%)" if total_options else "  N/A")
        print("=" * 80)

        # 保存最终结果
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                'mode': 'pointwise_vllm_local',
                'model': MODEL_PATH,
                'summary': {
                    'question_level': {
                        'total': total_count,
                        'evaluated': len(results),
                        'correct': question_correct_count,
                        'accuracy': question_correct_count / len(results) if results else 0,
                        'failed_extractions': failed_extractions,
                    },
                    'option_level': {
                        'total': total_options,
                        'correct': correct_options,
                        'accuracy': correct_options / total_options if total_options > 0 else 0,
                    }
                },
                'results': results
            }, f, indent=2, ensure_ascii=False)

        print(f"\nResults saved to: {OUTPUT_FILE}")

        # 删除checkpoint
        if os.path.exists(CHECKPOINT_FILE):
            try:
                os.remove(CHECKPOINT_FILE)
                print("Checkpoint file removed.")
            except Exception as e:
                print(f"Warning: Failed to remove checkpoint: {e}")

        # 显示错误案例
        incorrect_samples = [r for r in results if not r['is_correct'] and r.get('predicted_scores') is not None][:5]
        if incorrect_samples:
            print("\n" + "=" * 80)
            print("Sample Incorrect Questions (First 5)")
            print("=" * 80)
            for i, sample in enumerate(incorrect_samples, 1):
                print(f"\n{i}. Question ID: {sample['question_id']}")
                print(f"   Ground Truth:  {sample['ground_truth']}")
                print(f"   Predicted:     {sample['predicted_scores']}")
                print(f"   Options: {sample['correct_options']}/{sample['total_options']} correct")
                if sample.get('option_correctness'):
                    for opt, is_correct in sample['option_correctness'].items():
                        status = "ok" if is_correct else "xx"
                        print(f"     [{status}] {opt}: GT={sample['ground_truth'].get(opt)}, Pred={sample['predicted_scores'].get(opt)}")
                print("-" * 80)

    finally:
        await shutdown_engine()


if __name__ == "__main__":
    asyncio.run(main())
