import asyncio
import pickle
import json
import argparse
import signal
import os
import logging
import sys
import random
from typing import Dict, List, Tuple, Any, Optional, cast, Callable, Coroutine

try:
    import openai
except ImportError:
    print("Error: The 'openai' library is required. `pip install openai`")
    sys.exit(1)

from ragas.evaluation import EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import Faithfulness, ResponseRelevancy

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
try:
    from langchain_ollama.embeddings import OllamaEmbeddings
except ImportError:
    try:
        from langchain_community.embeddings import OllamaEmbeddings
    except ImportError:
        print("Error: Could not import OllamaEmbeddings.")
        sys.exit(1)

from dotenv import load_dotenv

# --- Globals ---
# Structure: { item_id: { metric_name: { "score": float|str, "data": {...} } } }
evaluation_results: Dict[str, Dict[str, Any]] = {} 
output_json_path: Optional[str] = None
is_interrupted: bool = False
METRIC_NAMES = ["faithfulness", "response_relevancy"]
SKIP_REASON_NO_CONTEXT = "SKIPPED_NO_CONTEXT"
SKIP_REASON_MISSING_FIELD = "SKIPPED_MISSING_FIELD"

# Setup logging
log_formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger("ragas_eval")
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)
if logger.hasHandlers(): logger.handlers.clear()
logger.addHandler(console_handler)

def save_results_and_exit(sig, frame):
    global evaluation_results, output_json_path, is_interrupted
    if is_interrupted: return
    is_interrupted = True
    logger.warning(f"\nInterruption signal {sig}. Saving results...")
    if output_json_path and evaluation_results:
        try:
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(evaluation_results, f, indent=4, sort_keys=True)
            logger.info(f"Saved {len(evaluation_results)} results to '{output_json_path}'.")
        except Exception as e: logger.error(f"Failed save: {e}"); sys.exit(1)
    logger.info("Exiting."); sys.exit(0)

def get_item_id(item: dict, index: int) -> str:
    return item.get("custom_id", f"__generated_index_{index}__")

def load_input_data(jsonl_file_path: str) -> list[dict]:
    data = []
    try:
        with open(jsonl_file_path, 'r', encoding='utf-8') as fp:
            for i, line in enumerate(fp):
                try: data.append(json.loads(line))
                except json.JSONDecodeError as e: logger.error(f"JSON error line {i+1}: {e}"); raise
        return data
    except Exception as e: logger.error(f"Failed read {jsonl_file_path}: {e}"); sys.exit(1)

async def retry_with_backoff(async_func, *args, max_retries=3, initial_delay=2.0, max_delay=45.0, backoff_factor=2.0, **kwargs):
    for attempt in range(max_retries + 1):
        try: return await async_func(*args, **kwargs)
        except openai.RateLimitError as e:
            if attempt == max_retries: raise
            delay = min(initial_delay * (backoff_factor ** attempt), max_delay)
            await asyncio.sleep(delay + random.uniform(-delay*0.1, delay*0.1))
        except Exception as e: raise

async def evaluate_single_metric(
    item_id: str, sample: SingleTurnSample, metric_name: str, metric_object: Any,
    results_dict: Dict[str, Dict[str, Any]], retry_config: Dict[str, Any]
) -> None:
    global is_interrupted
    if is_interrupted: return
    
    input_data_snapshot = {
        "question": sample.user_input,
        "contexts": sample.retrieved_contexts,
        "answer": sample.response
    }

    try:
        logger.debug(f"Evaluating {metric_name} for {item_id}...")
        score = await retry_with_backoff(metric_object.single_turn_ascore, sample, **retry_config)
        score_float = float(score) if score is not None else None
        
        if item_id not in results_dict: results_dict[item_id] = {}
        results_dict[item_id][metric_name] = {
            "score": score_float,
            "input_data": input_data_snapshot
        }
    except Exception as e:
        logger.error(f"Failed eval {metric_name} for {item_id}: {e.__class__.__name__}")
        if item_id not in results_dict: results_dict[item_id] = {}
        results_dict[item_id][metric_name] = {
            "score": None,
            "error": str(e),
            "input_data": input_data_snapshot
        }

async def main():
    global evaluation_results, output_json_path, is_interrupted

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-pickle-file", type=str, required=True)
    parser.add_argument("--output-json-file", type=str, required=True)
    parser.add_argument("--original-input-jsonl", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--initial-delay", type=float, default=2.0)
    parser.add_argument("--max-delay", type=float, default=45.0)
    parser.add_argument("--backoff-factor", type=float, default=2.0)
    args = parser.parse_args()
    
    output_json_path = args.output_json_file
    retry_config = {'max_retries': args.max_retries,'initial_delay': args.initial_delay,'max_delay': args.max_delay,'backoff_factor': args.backoff_factor}

    signal.signal(signal.SIGINT, save_results_and_exit)
    load_dotenv()

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o"))
    embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model="qllama/multilingual-e5-large:f16"))
    metrics = {"faithfulness": Faithfulness(llm=llm), "response_relevancy": ResponseRelevancy(llm=llm, embeddings=embeddings)}

    if os.path.exists(output_json_path):
        try:
            with open(output_json_path, "r", encoding="utf-8") as f: evaluation_results = json.load(f)
        except Exception: evaluation_results = {}

    with open(args.input_pickle_file, "rb") as f: loaded_pickle_data = pickle.load(f)
    items_for_evaluation = []
    if isinstance(loaded_pickle_data, EvaluationDataset):
        original_input_items = load_input_data(args.original_input_jsonl)
        for i, sample in enumerate(loaded_pickle_data.samples):
            item_id = get_item_id(original_input_items[i], i)
            items_for_evaluation.append((item_id, cast(SingleTurnSample, sample)))

    tasks_to_run_args = []
    for item_id, sample in items_for_evaluation:
        if not sample.retrieved_contexts:
            if item_id not in evaluation_results: evaluation_results[item_id] = {}
            for m_name in metrics.keys():
                if m_name not in evaluation_results[item_id]:
                    evaluation_results[item_id][m_name] = {"score": SKIP_REASON_NO_CONTEXT, "input_data": {"question": sample.user_input, "contexts": None, "answer": sample.response}}
            continue

        current_results = evaluation_results.get(item_id, {})
        for metric_name, metric_object in metrics.items():
            needs_eval = False
            
            if metric_name not in current_results:
                needs_eval = True
            else:
                prev_val = current_results[metric_name]
                if isinstance(prev_val, dict):
                    if prev_val.get("score") is None or prev_val.get("score") == SKIP_REASON_MISSING_FIELD:
                        needs_eval = True
                else:
                    needs_eval = True 

            if needs_eval:
                required = ["response", "retrieved_contexts"] if metric_name == "faithfulness" else ["user_input", "response"]
                missing = [f for f in required if not hasattr(sample, f) or getattr(sample, f) is None]
                
                if missing:
                    if item_id not in evaluation_results: evaluation_results[item_id] = {}
                    evaluation_results[item_id][metric_name] = {"score": SKIP_REASON_MISSING_FIELD, "missing": missing}
                else:
                    tasks_to_run_args.append((item_id, sample, metric_name, metric_object, evaluation_results, retry_config))

    if tasks_to_run_args:
        semaphore = asyncio.Semaphore(args.batch_size)
        async def run_with_semaphore(eval_args):
            item_id, sample, m_name, m_obj, res_dict, ret_cfg = eval_args
            async with semaphore:
                if not is_interrupted: await evaluate_single_metric(item_id, sample, m_name, m_obj, res_dict, ret_cfg)

        all_tasks = [asyncio.create_task(run_with_semaphore(arg)) for arg in tasks_to_run_args]
        for i, future in enumerate(asyncio.as_completed(all_tasks)):
            if is_interrupted: break
            try: await future
            except Exception as e: logger.error(f"Task error: {e}")

    if not is_interrupted and evaluation_results:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(evaluation_results, f, indent=4, sort_keys=True, ensure_ascii=False)
    
    logger.info("Done.")

if __name__ == "__main__":
    asyncio.run(main())
