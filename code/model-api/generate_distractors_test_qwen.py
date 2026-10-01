"""
干扰项生成脚本 - 基于推理错误分析生成高质量的干扰选项

核心改进:
1. **推理分析**: 模型先分析正确答案的生成过程
2. **错误识别**: 识别推理过程中容易出错的关键点
3. **针对性生成**: 基于具体错误点生成干扰项
4. **质量保证**: 
   - 所有干扰项各不相同（自动去重）
   - 长度风格与正确答案相似（0.5x ~ 2x）
   - 每个干扰项对应一个具体的推理错误

功能特性:
1. 自动生成：根据问题和正确答案自动生成干扰项
2. 异步并发：同时处理多个请求，提升速度
3. 断点续存：程序中断后可以从上次停止的地方继续
4. 实时保存：每处理完一定数量立即保存
5. 智能去重：自动过滤重复和不合格的干扰项

使用说明:
- 输入格式: {"q1": {"question": "...", "answer": "..."}, ...}
- 输出格式: {"q1": {"question": "...", "answer": "...", "distractors": ["...", "...", ...]}, ...}

干扰项生成策略:
- Step 1: 分析正确答案的推理过程
- Step 2: 识别可能的错误点（概念混淆、计算错误、不完整推理等）
- Step 3: 针对每个错误点生成一个干扰项
- Step 4: 验证去重，确保质量
"""

import json
import os
import asyncio
import time
import uuid
import argparse
from typing import Dict, Any, List, Tuple, Optional

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

try:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm import SamplingParams
    from transformers import AutoTokenizer
except ImportError:
    AsyncEngineArgs = None
    AsyncLLMEngine = None
    SamplingParams = None
    AutoTokenizer = None

# ================= 配置区域 =================
# API 配置 - OpenAI 格式
# 标准 OpenAI API
# API_KEY = "sk-..."
# BASE_URL = "https://api.openai.com/v1"
# MODEL_NAME = "gpt-4o"

# ModelArts MAAS API (兼容 OpenAI 格式)
API_KEY = "yhzy9VtrPip__J4S_ySzZP7-LCMbjYji1WPjki_c_BYOd3en1-a7nN7BMSSjT-Py8-jYNYjEWOsHKiaUuFqptA"
BASE_URL = "https://api.modelarts-maas.com/v2/"  # 与 reasoning.py 保持一致
MODEL_NAME = 'deepseek-v3.2'

# vLLM 本地服务
# API_KEY = "EMPTY"
# BASE_URL = "http://localhost:6009/v1"
# MODEL_NAME = "Qwen3-8B"

# vLLM 本地直连配置（不走 HTTP/API，直接用 AsyncLLMEngine）
RUN_MODE = os.getenv("DISTRACTOR_RUN_MODE", "vllm-replace")
VLLM_MODEL_PATH = os.getenv(
    "VLLM_MODEL_PATH",
    "/mnt/public/wwj/zhaozq/exp1/model/Qwen/Qwen3-8B",
)
VLLM_MAX_MODEL_LEN = int(os.getenv("VLLM_MAX_MODEL_LEN", "16384"))
VLLM_TENSOR_PARALLEL_SIZE = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1"))
VLLM_GPU_MEMORY_UTILIZATION = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.85"))
VLLM_TOP_P = float(os.getenv("VLLM_TOP_P", "0.9"))
VLLM_MAX_NEW_TOKENS = int(os.getenv("VLLM_MAX_NEW_TOKENS", "2000"))
VLLM_ENABLE_CHUNKED_PREFILL = os.getenv("VLLM_ENABLE_CHUNKED_PREFILL", "1") != "0"
VLLM_DISABLE_THINKING = os.getenv("VLLM_DISABLE_THINKING", "1") != "0"

# API 超时配置
API_TIMEOUT = 150.0  # 生成干扰项可能需要更长时间

# 文件路径
INPUT_FILE = "/Users/jyxc-dz-0101267/grema/dataset/TeleQnA/TeleQnA_test.json"
OUTPUT_FILE = "/Users/jyxc-dz-0101267/grema/dataset/TeleQnA/TeleQnA_test_vllm_wrong_options.json"

# 干扰项配置（api-sft 旧模式使用；vllm-replace 会按错误 option 数量生成）
NUM_DISTRACTORS = 1
DISTRACTOR_TYPES = [
    "partially_correct",  # 部分正确但不完整
    "common_misconception",  # 常见误解
    "related_concept",  # 相关但不正确的概念
    "technical_error"  # 技术上的错误
]

# 并发配置
MAX_CONCURRENT_REQUESTS = 10  # 并发数
BATCH_SIZE = 20  # 每处理多少条显示一次进度

# 创建异步OpenAI客户端（仅 api-sft 模式需要）
client = (
    AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=API_TIMEOUT)
    if AsyncOpenAI is not None
    else None
)

# vLLM 全局对象
llm_engine = None
tokenizer = None


# ================= 核心函数 =================

async def call_api(messages: List[Dict[str, str]], temperature: float = 0.7, max_tokens: int = 2000) -> str:
    """
    调用 OpenAI 兼容 API
    注意：生成干扰项使用较高的 temperature 以增加多样性
    """
    if client is None:
        raise RuntimeError("openai package is not installed. Install it or use vllm-replace mode.")

    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise Exception(f"API request failed: {str(e)}")


def _check_vllm_dependencies():
    """确认 vLLM 直连模式需要的依赖已经安装。"""
    missing = []
    if AsyncEngineArgs is None or AsyncLLMEngine is None or SamplingParams is None:
        missing.append("vllm")
    if AutoTokenizer is None:
        missing.append("transformers")
    if missing:
        raise RuntimeError(
            "Missing dependency for local vLLM mode: "
            + ", ".join(sorted(set(missing)))
            + ". Please install them in the runtime environment."
        )


async def initialize_vllm_engine(model_path: str = VLLM_MODEL_PATH):
    """初始化本地 vLLM AsyncLLMEngine 和 tokenizer。"""
    global llm_engine, tokenizer
    if llm_engine is not None and tokenizer is not None:
        return

    _check_vllm_dependencies()
    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True,
    )

    print("Loading local vLLM Async Engine...")
    engine_args = AsyncEngineArgs(
        model=model_path,
        tokenizer=model_path,
        max_model_len=VLLM_MAX_MODEL_LEN,
        trust_remote_code=True,
        tensor_parallel_size=VLLM_TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        enable_chunked_prefill=VLLM_ENABLE_CHUNKED_PREFILL,
    )
    llm_engine = AsyncLLMEngine.from_engine_args(engine_args)
    print("Local vLLM engine loaded.\n")


async def shutdown_vllm_engine():
    """显式关闭 vLLM 引擎，避免解释器退出时的析构异常。"""
    global llm_engine
    if llm_engine is None:
        return
    try:
        if hasattr(llm_engine, "shutdown") and callable(getattr(llm_engine, "shutdown")):
            result = llm_engine.shutdown()
            if asyncio.iscoroutine(result):
                await result
        if hasattr(llm_engine, "close") and callable(getattr(llm_engine, "close")):
            result = llm_engine.close()
            if asyncio.iscoroutine(result):
                await result
    except Exception:
        pass
    finally:
        llm_engine = None


def _tokenizer_has_tokens(tokenizer_obj: Any, tokens: List[str]) -> bool:
    """Check whether all special tokens exist in the tokenizer vocabulary."""
    try:
        vocab = tokenizer_obj.get_vocab()
        return all(token in vocab for token in tokens)
    except Exception:
        return False


def _format_messages_without_chat_template(messages: List[Dict[str, str]]) -> str:
    """Fallback prompt format for tokenizers without tokenizer.chat_template."""
    llama3_tokens = [
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]
    if tokenizer is not None and _tokenizer_has_tokens(tokenizer, llama3_tokens):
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


def _apply_chat_template(messages: List[Dict[str, str]]) -> str:
    """兼容 Qwen3 的 enable_thinking 参数，也兼容缺少 chat_template 的 tokenizer。"""
    if tokenizer is None:
        raise RuntimeError("Tokenizer is not initialized")
    if not getattr(tokenizer, "chat_template", None):
        return _format_messages_without_chat_template(messages)

    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if VLLM_DISABLE_THINKING:
        kwargs["enable_thinking"] = False

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except ValueError as e:
            if "chat_template" in str(e):
                return _format_messages_without_chat_template(messages)
            raise
    except ValueError as e:
        if "chat_template" in str(e):
            return _format_messages_without_chat_template(messages)
        raise


async def call_vllm(
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = VLLM_MAX_NEW_TOKENS,
        top_p: float = VLLM_TOP_P,
) -> str:
    """
    用本地 vLLM AsyncLLMEngine 调用模型，签名与 call_api 基本一致。
    这是直连本地模型，不需要启动 OpenAI-compatible API server。
    """
    if llm_engine is None or tokenizer is None:
        await initialize_vllm_engine()

    prompt_text = _apply_chat_template(messages)
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    request_id = str(uuid.uuid4())
    results_generator = llm_engine.generate(prompt_text, sampling_params, request_id)

    final_output = None
    async for request_output in results_generator:
        final_output = request_output

    if final_output is None or not final_output.outputs:
        raise RuntimeError("vLLM returned an empty generation result")

    return final_output.outputs[0].text.strip()


def load_data(filepath: str) -> Dict[str, Any]:
    """
    加载 SFT 格式数据并转换为 QA 对
    
    输入格式: [{"instruction": "...", "input": "...", "output": "..."}, ...]
    输出格式: {"q_0": {"question": "...", "answer": "..."}, ...}
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    
    # 转换为字典格式
    qa_dict = {}
    for idx, item in enumerate(data_list):
        question_id = f"q_{idx}"
        qa_dict[question_id] = {
            "question": item.get("input", ""),
            "answer": item.get("output", ""),
            "instruction": item.get("instruction", "")  # 保留 instruction 以备后用
        }
    
    return qa_dict


def load_teleqna_choice_data(filepath: str) -> Dict[str, Any]:
    """
    加载 TeleQnA 多选题格式数据。

    输入格式:
    {
      "question 0": {
        "question": "...",
        "option 1": "...",
        "option 2": "...",
        "answer": {"option 1": 1, "option 2": 0}
      }
    }
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("TeleQnA choice data must be a JSON object keyed by question id")
    return data


def _option_sort_key(option_key: str) -> Tuple[int, str]:
    """按 option 后面的数字排序，无法解析数字时排在后面。"""
    import re
    match = re.search(r'option\s+(\d+)', option_key, re.IGNORECASE)
    if match:
        return int(match.group(1)), option_key
    return 10**9, option_key


def _is_label_value(value: Any, expected: int) -> bool:
    """兼容 int/bool/str 形式的 1/0 标注。"""
    if isinstance(value, bool):
        return int(value) == expected
    if isinstance(value, (int, float)):
        return int(value) == expected
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "correct", "yes"}:
            return expected == 1
        if normalized in {"0", "false", "incorrect", "wrong", "no"}:
            return expected == 0
    return False


def _resolve_option_key(question_data: Dict[str, Any], answer_key: str) -> str:
    """answer 里的 key 可能大小写不同，这里映射回实际 option 字段名。"""
    if answer_key in question_data:
        return answer_key
    option_key_map = {
        key.lower(): key
        for key in question_data.keys()
        if key.lower().startswith("option ")
    }
    return option_key_map.get(answer_key.lower(), answer_key)


def get_labeled_option_keys(question_data: Dict[str, Any], expected: int) -> List[str]:
    """获取 answer 中标注为 expected 的 option key。"""
    answer = question_data.get("answer", {})
    if not isinstance(answer, dict):
        return []

    keys = [
        _resolve_option_key(question_data, option_key)
        for option_key, value in answer.items()
        if _is_label_value(value, expected)
    ]
    return sorted(keys, key=_option_sort_key)


def get_option_texts(question_data: Dict[str, Any], option_keys: List[str]) -> List[str]:
    """按 option key 提取非空选项文本。"""
    texts = []
    for key in option_keys:
        text = question_data.get(key, "")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return texts


def replace_wrong_options(
        question_data: Dict[str, Any],
        wrong_option_keys: List[str],
        new_distractors: List[str],
) -> Dict[str, Any]:
    """保留原题结构，只替换错误选项的文本。"""
    replaced = json.loads(json.dumps(question_data, ensure_ascii=False))
    for option_key, distractor in zip(wrong_option_keys, new_distractors):
        replaced[option_key] = distractor
    return replaced


async def save_data_safe(data: Dict[str, Any], filepath: str, lock: asyncio.Lock):
    """线程安全地保存数据到文件"""
    async with lock:
        data_copy = json.loads(json.dumps(data))
        temp_filepath = filepath + ".tmp"
        with open(temp_filepath, 'w', encoding='utf-8') as f:
            json.dump(data_copy, f, indent=4, ensure_ascii=False)
        os.replace(temp_filepath, filepath)


def format_to_multiple_choice(question_id: str, qa_data: Dict[str, Any], distractors: List[str]) -> Dict[str, Any]:
    """
    将 QA 对和干扰项格式化为多选题格式
    
    输入: 
      - question_id: "q_123"
      - qa_data: {"question": "...", "answer": "..."}
      - distractors: ["distractor1", "distractor2", "distractor3"]
    
    输出格式:
      {
        "question": "...",
        "option 1": "...",
        "option 2": "...",
        "option 3": "...",
        "option 4": "...",
        "answer": "option X"
      }
    """
    import random
    
    question = qa_data.get("question", "")
    correct_answer = qa_data.get("answer", "")
    
    # 组合所有选项（正确答案 + 干扰项）
    all_options = [correct_answer] + distractors
    
    # 随机打乱顺序
    random.shuffle(all_options)
    
    # 找到正确答案的位置
    correct_index = all_options.index(correct_answer) + 1  # 1-based index
    
    # 构建输出格式
    result = {"question": question}
    for i, option in enumerate(all_options, 1):
        result[f"option {i}"] = option
    result["answer"] = f"option {correct_index}"
    
    return result


def build_distractor_generation_prompt(question: str, correct_answer: str, num_distractors: int = 4) -> Tuple[str, str]:
    """
    构建生成干扰项的提示词
    
    改进设计原则：
    1. 先分析正确答案的生成过程（推理链）
    2. 识别推理过程中容易出错的关键点
    3. 基于这些错误点生成针对性的干扰项
    4. 确保干扰项各不相同且长度风格一致
    """
    system_prompt = """You are an expert in telecommunications technology. Your task is to generate high-quality distractors by analyzing potential reasoning errors."""

    distractor_schema = ",\n".join(
        [
            f'''  "distractor_{i}": {{
    "error_type": "What type of error this represents",
    "text": "The distractor text"
  }}'''
            for i in range(1, num_distractors + 1)
        ]
    )

    user_prompt = f"""# Question
{question}

# Correct Answer
{correct_answer}

# Task
Generate {num_distractors} distinct, high-quality distractors (incorrect answer options) for this question.

# Step-by-Step Approach

## Step 1: Analyze the Correct Answer Generation Process
First, think about how the correct answer was derived:
- What knowledge or reasoning steps are needed to arrive at this answer?
- What are the key concepts or facts involved?
- What calculations or logical steps are required?

## Step 2: Identify Potential Error Points
Consider where someone might make mistakes in the reasoning process:
- **Conceptual confusion**: Mixing up related but different concepts
- **Incomplete reasoning**: Stopping halfway through the logical process
- **Calculation errors**: Making arithmetic or unit conversion mistakes
- **Misconceptions**: Common misunderstandings in this field
- **Outdated knowledge**: Using old standards or deprecated information
- **Overgeneralization**: Applying rules too broadly

## Step 3: Generate Distractors Based on These Errors
For each distractor, identify a specific error point and create an answer that would result from that mistake.

# Requirements
1. **Distinct**: Each distractor must be UNIQUE and different from others
2. **Plausible**: Should seem reasonable to someone with incomplete knowledge
3. **Error-Based**: Each should represent a specific, realistic reasoning error
4. **Style Match**: Match the length, format, and technical level of the correct answer
5. **Technically Sound Format**: Use proper terminology and formatting
6. **Avoid**: 
   - Don't make distractors too obviously wrong
   - Don't create distractors that are very similar to each other
   - Don't use absurd or nonsensical options

# Output Format
Provide your analysis and exactly {num_distractors} distractors in the following format:

```json
{{
  "reasoning_analysis": "Brief explanation of how the correct answer is derived and key error points",
{distractor_schema}
}}
```

Generate the analysis and distractors now:"""

    return system_prompt, user_prompt


def build_wrong_option_replacement_prompt(
        question: str,
        correct_answer: str,
        existing_wrong_options: List[str],
        num_distractors: int = 1,
) -> Tuple[str, str]:
    """
    构建 TeleQnA 错误选项替换提示词。

    相比通用干扰项生成，这里会显式告诉模型旧错误选项只是要被替换的内容，
    新生成结果不能照抄或轻微改写旧错误选项。
    """
    system_prompt = (
        "You are an expert in telecommunications technology. "
        "Generate plausible but incorrect multiple-choice distractors."
    )
    old_options = "\n".join(
        f"{idx}. {text}" for idx, text in enumerate(existing_wrong_options, 1)
    ) or "None"
    distractor_schema = ",\n".join(
        [
            f'''  "distractor_{i}": {{
    "error_type": "A specific realistic reasoning error",
    "text": "The new incorrect answer option"
  }}'''
            for i in range(1, num_distractors + 1)
        ]
    )

    user_prompt = f"""# Question
{question}

# Correct Answer
{correct_answer}

# Existing Incorrect Options To Replace
{old_options}

# Task
Generate exactly {num_distractors} new incorrect answer option(s) for this question.

# Requirements
1. The new option(s) must be incorrect but technically plausible.
2. Do not copy or paraphrase the existing incorrect option(s).
3. Do not produce the correct answer or a semantically equivalent answer.
4. Match the style, length, and technical level of the correct answer.
5. Return only valid JSON. No Markdown fences and no extra explanation outside JSON.

# Output JSON Schema
{{
{distractor_schema}
}}
"""
    return system_prompt, user_prompt


def parse_distractors_from_response(response_text: str, num_expected: int = 4) -> List[str]:
    """
    从模型响应中提取干扰项
    支持新格式（带 error_type 和 text）和旧格式
    """
    import re
    distractors = []
    
    # 尝试提取新的 JSON 格式（带 error_type 和 text）
    try:
        json_candidates = []
        fenced_match = re.search(r'```(?:json)?\s*(\{.*\})\s*```', response_text, re.DOTALL)
        if fenced_match:
            json_candidates.append(fenced_match.group(1))
        raw_match = re.search(r'(\{.*\})', response_text, re.DOTALL)
        if raw_match:
            json_candidates.append(raw_match.group(1))

        for json_str in json_candidates:
            distractor_dict = json.loads(json_str)
            
            # 新格式：distractor_1: {"error_type": "...", "text": "..."}
            for i in range(1, num_expected + 1):
                key = f"distractor_{i}"
                if key in distractor_dict:
                    item = distractor_dict[key]
                    if isinstance(item, dict) and 'text' in item:
                        distractors.append(item['text'])
                    elif isinstance(item, str):
                        # 兼容旧格式
                        distractors.append(item)
            if len(distractors) >= num_expected:
                break
        
        # 如果 JSON 提取成功且数量足够，返回
        if len(distractors) >= num_expected:
            # 去重：确保所有干扰项各不相同
            unique_distractors = []
            seen = set()
            for d in distractors:
                d_lower = d.lower().strip()
                if d_lower not in seen:
                    unique_distractors.append(d)
                    seen.add(d_lower)
            return unique_distractors[:num_expected]
    except Exception as e:
        print(f"  JSON parsing error: {e}")
        pass
    
    # 尝试提取带 "text": 的格式
    try:
        text_matches = re.findall(r'"text"\s*:\s*"([^"]+)"', response_text)
        if text_matches and len(text_matches) >= num_expected:
            # 去重
            unique_distractors = []
            seen = set()
            for d in text_matches:
                d_lower = d.lower().strip()
                if d_lower not in seen:
                    unique_distractors.append(d)
                    seen.add(d_lower)
            return unique_distractors[:num_expected]
    except:
        pass
    
    # 尝试提取编号列表格式
    patterns = [
        r'(?:distractor[_\s]*|option[_\s]*)(\d+)[:\s]*["\']?(.*?)["\']?(?=\n|$)',
        r'(\d+)\.\s*["\']?(.*?)["\']?(?=\n\d+\.|$)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, response_text, re.IGNORECASE | re.MULTILINE)
        if matches:
            potential = [match[1].strip() for match in matches if match[1].strip() and len(match[1].strip()) > 10]
            if len(potential) >= num_expected:
                # 去重
                unique_distractors = []
                seen = set()
                for d in potential:
                    d_lower = d.lower().strip()
                    if d_lower not in seen:
                        unique_distractors.append(d)
                        seen.add(d_lower)
                return unique_distractors[:num_expected]
    
    # 如果都失败了，按行分割
    lines = response_text.strip().split('\n')
    potential_distractors = [line.strip().strip('"\'').strip() 
                            for line in lines 
                            if line.strip() and len(line.strip()) > 10]
    
    if len(potential_distractors) >= num_expected:
        # 去重
        unique_distractors = []
        seen = set()
        for d in potential_distractors:
            d_lower = d.lower().strip()
            if d_lower not in seen:
                unique_distractors.append(d)
                seen.add(d_lower)
        return unique_distractors[:num_expected]
    
    return distractors if distractors else []


def validate_and_deduplicate_distractors(
        distractors: List[str], 
        correct_answer: str, 
        min_length_ratio: float = 0.5,
        max_length_ratio: float = 2.0
) -> List[str]:
    """
    验证和去重干扰项
    
    要求：
    1. 干扰项各不相同（不区分大小写）
    2. 干扰项与正确答案不同
    3. 长度与正确答案相近（0.5x ~ 2x）
    """
    if not distractors:
        return []
    
    correct_len = len(correct_answer)
    min_len = int(correct_len * min_length_ratio)
    max_len = int(correct_len * max_length_ratio)
    
    validated = []
    seen = set()
    correct_lower = correct_answer.lower().strip()
    
    for d in distractors:
        d_stripped = d.strip()
        d_lower = d_stripped.lower()
        
        # 检查是否与已有的重复
        if d_lower in seen:
            continue
        
        # 检查是否与正确答案相同
        if d_lower == correct_lower:
            continue
        
        # 检查长度是否合理
        if len(d_stripped) < min_len or len(d_stripped) > max_len:
            continue
        
        validated.append(d_stripped)
        seen.add(d_lower)
    
    return validated


def _normalize_option_text(text: str) -> str:
    """用于去重和等价检查的轻量归一化。"""
    import re
    text = re.sub(r'\s+', ' ', text or '').strip().strip('"\'`')
    text = re.sub(r'^[\-\*\d\.\)\s]+', '', text).strip()
    return text.lower()


def _clean_generated_option(text: str) -> str:
    """清理模型输出里常见的列表符号和多余引号。"""
    import re
    text = re.sub(r'\s+', ' ', text or '').strip()
    text = re.sub(r'^[\-\*\d\.\)\s]+', '', text).strip()
    text = text.strip('"\'` ')
    return text


def select_replacement_distractors(
        candidates: List[str],
        correct_answers: List[str],
        existing_wrong_options: List[str],
        required_count: int,
) -> List[str]:
    """
    从模型候选中选出可用于替换错误选项的文本。

    第一轮优先选择长度风格接近正确答案的候选；如果数量不足，再放宽长度限制，
    但仍避免和正确答案、旧错误答案重复。
    """
    blocked = {
        _normalize_option_text(text)
        for text in correct_answers + existing_wrong_options
        if text
    }
    correct_lengths = [len(text) for text in correct_answers if text]
    reference_len = int(sum(correct_lengths) / len(correct_lengths)) if correct_lengths else 40
    min_len = max(2, int(reference_len * 0.2))
    max_len = max(80, int(reference_len * 3.0))

    preferred = []
    relaxed = []
    seen = set()

    for candidate in candidates:
        cleaned = _clean_generated_option(candidate)
        if not cleaned:
            continue
        normalized = _normalize_option_text(cleaned)
        if normalized in seen or normalized in blocked:
            continue
        seen.add(normalized)

        if min_len <= len(cleaned) <= max_len:
            preferred.append(cleaned)
        else:
            relaxed.append(cleaned)

    return (preferred + relaxed)[:required_count]


async def generate_replacement_distractors_for_question(
        question_id: str,
        question_data: Dict[str, Any],
        semaphore: asyncio.Semaphore,
) -> Tuple[str, Optional[Dict[str, Any]], Any]:
    """
    为 TeleQnA 多选题生成新的错误选项，并返回替换后的题目。

    返回: (question_id, replaced_question_data, error_info)
    """
    async with semaphore:
        try:
            question = question_data.get("question", "")
            correct_option_keys = get_labeled_option_keys(question_data, expected=1)
            wrong_option_keys = get_labeled_option_keys(question_data, expected=0)
            correct_answers = get_option_texts(question_data, correct_option_keys)
            existing_wrong_options = get_option_texts(question_data, wrong_option_keys)

            if not question:
                return question_id, None, "Missing question"
            if not correct_answers:
                return question_id, None, "Missing correct option"
            if not wrong_option_keys:
                return question_id, None, "Missing wrong option"

            num_distractors = len(wrong_option_keys)
            correct_answer_text = " / ".join(correct_answers)
            system_prompt, user_prompt = build_wrong_option_replacement_prompt(
                question=question,
                correct_answer=correct_answer_text,
                existing_wrong_options=existing_wrong_options,
                num_distractors=num_distractors,
            )

            response = await call_vllm(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=VLLM_MAX_NEW_TOKENS,
                top_p=VLLM_TOP_P,
            )
            candidates = parse_distractors_from_response(response, num_distractors)
            selected_distractors = select_replacement_distractors(
                candidates=candidates,
                correct_answers=correct_answers,
                existing_wrong_options=existing_wrong_options,
                required_count=num_distractors,
            )

            if len(selected_distractors) < num_distractors:
                return (
                    question_id,
                    None,
                    f"Only {len(selected_distractors)}/{num_distractors} valid replacement distractors",
                )

            replaced_item = replace_wrong_options(
                question_data,
                wrong_option_keys,
                selected_distractors,
            )
            return question_id, replaced_item, None

        except Exception as e:
            print(f"  Error replacing wrong options for {question_id}: {e}")
            return question_id, None, str(e)


async def generate_distractors_for_question(
        question_id: str,
        qa_data: Dict[str, Any],
        num_distractors: int,
        semaphore: asyncio.Semaphore
) -> Tuple[str, List[str], Any]:
    """
    为单个问题生成干扰项
    
    返回: (question_id, distractors_list, error_info)
    """
    async with semaphore:
        try:
            question = qa_data.get('question', '')
            correct_answer = qa_data.get('answer', '')
            
            if not question or not correct_answer:
                return question_id, [], "Missing question or answer"
            
            # 构建提示词
            system_prompt, user_prompt = build_distractor_generation_prompt(
                question, correct_answer, num_distractors
            )
            
            # 调用 API
            response = await call_api(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,  # 较高温度以增加多样性
                max_tokens=2000,
            )
            
            # 提取干扰项
            distractors = parse_distractors_from_response(response, num_distractors)
            
            # 验证和去重
            validated_distractors = validate_and_deduplicate_distractors(
                distractors, correct_answer
            )
            
            if len(validated_distractors) < num_distractors:
                print(f"  Warning: Only {len(validated_distractors)}/{num_distractors} valid unique distractors for {question_id}")
            
            return question_id, validated_distractors, None
            
        except Exception as e:
            print(f"  Error generating distractors for {question_id}: {e}")
            return question_id, [], str(e)


async def process_batch(
        items: List[Tuple[str, Dict[str, Any]]],
        num_distractors: int,
        semaphore: asyncio.Semaphore
) -> List[Tuple[str, List[str], Any]]:
    """并发处理一批问题"""
    tasks = [
        generate_distractors_for_question(key, item, num_distractors, semaphore)
        for key, item in items
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # 处理异常
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            key, _ = items[i]
            processed_results.append((key, [], str(result)))
        else:
            processed_results.append(result)
    
    return processed_results


async def process_replacement_batch(
        items: List[Tuple[str, Dict[str, Any]]],
        semaphore: asyncio.Semaphore,
) -> List[Tuple[str, Optional[Dict[str, Any]], Any]]:
    """并发处理一批 TeleQnA 错误选项替换任务。"""
    tasks = [
        generate_replacement_distractors_for_question(key, item, semaphore)
        for key, item in items
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            key, _ = items[i]
            processed_results.append((key, None, str(result)))
        else:
            processed_results.append(result)

    return processed_results


# ================= 主逻辑 =================

async def main_api_sft_to_options(input_file: str = INPUT_FILE, output_file: str = OUTPUT_FILE):
    print("=" * 80)
    print("Multiple Choice Question Generator - OpenAI Compatible API")
    print("=" * 80)
    print(f"API Endpoint: {BASE_URL}")
    print(f"Model: {MODEL_NAME}")
    print(f"Number of distractors: {NUM_DISTRACTORS} (Total 4 options)")
    print(f"Max Concurrent Requests: {MAX_CONCURRENT_REQUESTS}")
    print(f"\nInput Format: SFT format (instruction, input, output)")
    print(f"Output Format: Multiple choice (question, option 1-4, answer)")
    print("=" * 80)
    
    # 1. 加载数据
    print(f"\nLoading SFT data from {input_file}...")
    dataset = load_data(input_file)
    print(f"Loaded {len(dataset)} QA pairs")
    
    # 2. 加载或创建输出文件（断点续训）
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            output_data = json.load(f)
        # 从输出文件中提取已处理的原始 key (q_XXX)
        processed_keys = set()
        for out_key in output_data.keys():
            # 从 "question 123" 反推原始 key "q_123"
            if out_key.startswith("question "):
                idx = out_key.split()[1]
                processed_keys.add(f"q_{idx}")
        
        items_to_process = [(key, item) for key, item in dataset.items() 
                           if key not in processed_keys]
        print(f"Found existing output file with {len(output_data)} items")
    else:
        output_data = {}
        items_to_process = list(dataset.items())
    
    total_to_process = len(items_to_process)
    print(f"Questions to process: {total_to_process}")
    
    if total_to_process == 0:
        print("All questions have been processed!")
        return
    
    # 3. 创建信号量和文件锁
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    file_lock = asyncio.Lock()
    
    # 4. 分批处理
    start_time = time.time()
    processed_count = 0
    success_count = 0
    error_count = 0
    partial_success_count = 0
    
    for batch_start in range(0, total_to_process, MAX_CONCURRENT_REQUESTS):
        batch_end = min(batch_start + MAX_CONCURRENT_REQUESTS, total_to_process)
        batch = items_to_process[batch_start:batch_end]
        
        print(f"\nProcessing batch {batch_start // MAX_CONCURRENT_REQUESTS + 1} "
              f"(items {batch_start + 1}-{batch_end} of {total_to_process})...")
        
        # 并发处理当前批次
        results = await process_batch(batch, NUM_DISTRACTORS, semaphore)
        
        # 处理结果并更新数据
        batch_updates = {}
        for key, distractors, error in results:
            processed_count += 1
            
            if error:
                error_count += 1
                print(f"  [{processed_count}/{total_to_process}] ✗ {key[:30]}... Error: {error}")
            elif len(distractors) >= NUM_DISTRACTORS:
                # 完全成功：有足够的干扰项
                success_count += 1
                
                # 使用前 NUM_DISTRACTORS 个干扰项
                selected_distractors = distractors[:NUM_DISTRACTORS]
                
                # 格式化为多选题格式
                formatted_item = format_to_multiple_choice(key, dataset[key], selected_distractors)
                
                # 生成输出 key: "question XXX" (从 "q_123" 提取数字)
                if key.startswith("q_"):
                    question_num = key[2:]  # 提取数字部分
                    output_key = f"question {question_num}"
                else:
                    output_key = f"question {processed_count}"
                
                output_data[output_key] = formatted_item
                batch_updates[output_key] = formatted_item
                
                if processed_count % 5 == 0:
                    print(f"  [{processed_count}/{total_to_process}] ✓ {output_key}... (4 options generated)")
            else:
                # 部分成功：干扰项不足
                partial_success_count += 1
                if len(distractors) > 0:
                    # 如果至少有一些干扰项，仍然保存
                    formatted_item = format_to_multiple_choice(key, dataset[key], distractors)
                    
                    if key.startswith("q_"):
                        question_num = key[2:]
                        output_key = f"question {question_num}"
                    else:
                        output_key = f"question {processed_count}"
                    
                    output_data[output_key] = formatted_item
                    batch_updates[output_key] = formatted_item
                    print(f"  [{processed_count}/{total_to_process}] ⚠ {output_key}... (only {len(distractors)+1} options)")
                else:
                    print(f"  [{processed_count}/{total_to_process}] ✗ {key}... (no valid distractors)")
        
        # 批量写入文件
        if batch_updates:
            await save_data_safe(output_data, output_file, file_lock)
        
        # 定期显示进度
        if processed_count % BATCH_SIZE == 0 or batch_end == total_to_process:
            elapsed = time.time() - start_time
            avg_time = elapsed / processed_count if processed_count > 0 else 0
            remaining = (total_to_process - processed_count) * avg_time
            
            print(f"\n--- Progress Update ---")
            print(f"Processed: {processed_count}/{total_to_process} ({processed_count * 100 / total_to_process:.1f}%)")
            print(f"Success: {success_count} | Partial: {partial_success_count} | Errors: {error_count}")
            print(f"Elapsed: {elapsed:.1f}s | Avg: {avg_time:.2f}s/item")
            print(f"Estimated remaining: {remaining / 60:.1f} minutes")
            print(f"Output saved to {output_file}\n")
    
    # 5. 最终保存
    await save_data_safe(output_data, output_file, file_lock)
    
    total_time = time.time() - start_time
    
    print(f"\n{'=' * 80}")
    print("Distractor Generation Complete!")
    print(f"{'=' * 80}")
    print(f"Total processed: {processed_count}")
    print(f"Full success: {success_count} (4 options)")
    print(f"Partial success: {partial_success_count} (< 4 options)")
    print(f"Errors: {error_count}")
    print(f"\nTotal time: {total_time / 60:.1f} minutes")
    print(f"Average time per item: {total_time / processed_count:.2f} seconds")
    print(f"\nOutput saved to: {output_file}")
    print(f"\nOutput format:")
    print(f"  - Key: 'question XXX'")
    print(f"  - Fields: 'question', 'option 1-4', 'answer' (option X)")


async def main_vllm_replace_wrong_options(
        input_file: str = INPUT_FILE,
        output_file: str = OUTPUT_FILE,
        model_path: str = VLLM_MODEL_PATH,
):
    print("=" * 80)
    print("TeleQnA Wrong Option Replacer - Local vLLM")
    print("=" * 80)
    print(f"Input:  {input_file}")
    print(f"Output: {output_file}")
    print(f"Model:  {model_path}")
    print(f"Max Concurrent Requests: {MAX_CONCURRENT_REQUESTS}")
    print("=" * 80)

    await initialize_vllm_engine(model_path)

    print(f"\nLoading TeleQnA choice data from {input_file}...")
    dataset = load_teleqna_choice_data(input_file)
    print(f"Loaded {len(dataset)} questions")

    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            output_data = json.load(f)
        processed_keys = set(output_data.keys())
        print(f"Found existing output file with {len(output_data)} processed items")
    else:
        output_data = {}
        processed_keys = set()

    items_to_process = [
        (key, item)
        for key, item in dataset.items()
        if key not in processed_keys
    ]
    total_to_process = len(items_to_process)
    print(f"Questions to process: {total_to_process}")

    if total_to_process == 0:
        print("All questions have been processed!")
        return

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    file_lock = asyncio.Lock()
    start_time = time.time()
    processed_count = 0
    success_count = 0
    error_count = 0

    for batch_start in range(0, total_to_process, MAX_CONCURRENT_REQUESTS):
        batch_end = min(batch_start + MAX_CONCURRENT_REQUESTS, total_to_process)
        batch = items_to_process[batch_start:batch_end]

        print(f"\nProcessing batch {batch_start // MAX_CONCURRENT_REQUESTS + 1} "
              f"(items {batch_start + 1}-{batch_end} of {total_to_process})...")

        results = await process_replacement_batch(batch, semaphore)
        batch_updates = {}

        for key, replaced_item, error in results:
            processed_count += 1
            if error or replaced_item is None:
                error_count += 1
                print(f"  [{processed_count}/{total_to_process}] ✗ {key} Error: {error}")
                continue

            success_count += 1
            output_data[key] = replaced_item
            batch_updates[key] = replaced_item
            if processed_count % 5 == 0:
                print(f"  [{processed_count}/{total_to_process}] ✓ {key} wrong option replaced")

        if batch_updates:
            await save_data_safe(output_data, output_file, file_lock)

        if processed_count % BATCH_SIZE == 0 or batch_end == total_to_process:
            elapsed = time.time() - start_time
            avg_time = elapsed / processed_count if processed_count > 0 else 0
            remaining = (total_to_process - processed_count) * avg_time

            print(f"\n--- Progress Update ---")
            print(f"Processed: {processed_count}/{total_to_process} ({processed_count * 100 / total_to_process:.1f}%)")
            print(f"Success: {success_count} | Errors: {error_count}")
            print(f"Elapsed: {elapsed:.1f}s | Avg: {avg_time:.2f}s/item")
            print(f"Estimated remaining: {remaining / 60:.1f} minutes")
            print(f"Output saved to {output_file}\n")

    await save_data_safe(output_data, output_file, file_lock)

    total_time = time.time() - start_time
    print(f"\n{'=' * 80}")
    print("Wrong Option Replacement Complete!")
    print(f"{'=' * 80}")
    print(f"Total processed: {processed_count}")
    print(f"Success: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Total time: {total_time / 60:.1f} minutes")
    if processed_count:
        print(f"Average time per item: {total_time / processed_count:.2f} seconds")
    print(f"Output saved to: {output_file}")
    print("Output format is unchanged: question/options/answer labels are preserved.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate/replace TeleQnA distractors with API or local vLLM."
    )
    parser.add_argument(
        "--mode",
        choices=["vllm-replace", "api-sft"],
        default=RUN_MODE,
        help="vllm-replace: replace wrong options in TeleQnA JSON; api-sft: original API SFT-to-MCQ flow.",
    )
    parser.add_argument("--input-file", default=INPUT_FILE)
    parser.add_argument("--output-file", default=OUTPUT_FILE)
    parser.add_argument("--model-path", default=VLLM_MODEL_PATH)
    return parser.parse_args()


async def main():
    args = parse_args()
    try:
        if args.mode == "api-sft":
            await main_api_sft_to_options(args.input_file, args.output_file)
        else:
            await main_vllm_replace_wrong_options(
                input_file=args.input_file,
                output_file=args.output_file,
                model_path=args.model_path,
            )
    finally:
        await shutdown_vllm_engine()


if __name__ == "__main__":
    asyncio.run(main())
