import requests
import pickle
from ragas.evaluation import SingleTurnSample, EvaluationDataset
import logging
import json
import argparse
import sys
import signal 
import os 

# --- Configuration ---
RAG_API_URL = "http://localhost:8000/chat/completions/evaluation"

processed_samples_dict = {}
output_pickle_path = None
is_interrupted = False

log_formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger()
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)
if logger.hasHandlers():
    logger.handlers.clear()
logger.addHandler(console_handler)


# --- Signal Handler ---
def save_progress_and_exit(sig, frame):
    """Signal handler for SIGINT (Ctrl+C). Saves current progress dict and exits."""
    global processed_samples_dict, output_pickle_path, is_interrupted
    if is_interrupted:
        return
    is_interrupted = True

    logger.warning(f"\nInterruption detected (Signal {sig}). Saving progress...")
    if output_pickle_path and processed_samples_dict:
        try:
            with open(output_pickle_path, "wb") as f:
                pickle.dump(processed_samples_dict, f)
            logger.info(f"Successfully saved progress for {len(processed_samples_dict)} items to '{output_pickle_path}'.")
            logger.info("Rerun the script to resume processing.")
        except Exception as e:
            logger.error(f"Failed to save progress to {output_pickle_path}: {e}")
            sys.exit(1)
    elif not processed_samples_dict:
         logger.warning("No samples processed yet, nothing to save.")
    else:
         logger.error("Output path not set, cannot save progress.")

    logger.info("Exiting script.")
    sys.exit(0)

# --- Helper Functions ---

def query_rag_system(question: str) -> tuple[list[str] | None, str | None]:
    payload = {
        "messages": [{"role": "user", "content": question}],
        "model": "custom_rag_model",
        "stream": False
    }
    try:
        logger.info(f"Querying API for question: '{question[:50]}...'")
        response = requests.post(RAG_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        response_data = response.json()
        references = response_data.get("references")
        if references is None or not isinstance(references, list):
             logger.warning(f"Could not find 'references' list in response for question: '{question[:50]}...'")
             references = []
        model_response_data = response_data.get("model_response")
        assistant_content = None
        if model_response_data and isinstance(model_response_data, dict):
             choices = model_response_data.get("choices")
             if choices and isinstance(choices, list) and len(choices) > 0:
                 message = choices[0].get("message")
                 if message and isinstance(message, dict) and message.get("role") == "assistant":
                     assistant_content = message.get("content")
        if assistant_content is None:
             logger.error(f"Could not extract assistant content for question: '{question[:50]}...'")
             logger.debug(f"Full API response: {json.dumps(response_data, indent=2)}")
             return None, None
        logger.info(f"Successfully received response for question: '{question[:50]}...'")
        return references, assistant_content
    except requests.exceptions.Timeout:
        logger.error(f"API request timed out for question '{question[:50]}...'")
        return None, None
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed for question '{question[:50]}...': {e}")
        return None, None
    except json.JSONDecodeError as e:
         logger.error(f"Failed to decode JSON response for question '{question[:50]}...': {e}")
         logger.debug(f"Response text: {response.text}")
         return None, None
    except Exception as e:
        logger.error(f"An unexpected error occurred during API query for question '{question[:50]}...': {e}")
        return None, None


def get_item_id(item: dict, index: int) -> str:
    return item.get("custom_id", f"__generated_index_{index}__")

def process_items(items_to_process: list[dict], all_input_data: list[dict]):
    """
    Processes a list of input items, querying the RAG system and adding
    results to the global `processed_samples_dict`.

    Args:
        items_to_process: List of input dictionaries that still need processing.
        all_input_data: The original full list of input data (used for index mapping).
    """
    global processed_samples_dict, is_interrupted # Access global dict and flag

    total_to_process = len(items_to_process)
    logger.info(f"Starting processing for {total_to_process} remaining items.")

    original_indices = {id(item): i for i, item in enumerate(all_input_data)}

    for i, item in enumerate(items_to_process):
        if is_interrupted:
            logger.warning("Interrupt flag set, stopping processing loop.")
            break

        # --- Determine Item ID ---
        original_index = original_indices.get(id(item), -1)
        if original_index == -1 and "custom_id" not in item:
             try:
                 original_index = all_input_data.index(item)
             except ValueError:
                  logger.error(f"Could not determine original index for item {i+1}/{total_to_process}. Skipping.")
                  continue

        item_id = get_item_id(item, original_index)

        logger.info(f"Processing item {i+1}/{total_to_process} (ID: {item_id})")

        question = item.get("fixed_question")
        ground_truth_answer = item.get("abs_answer")

        if not question or not ground_truth_answer:
            logger.warning(f"Skipping item {item_id}: Missing 'fixed_question' or 'abs_answer'.")
            continue

        retrieved_contexts, model_response = query_rag_system(question)

        if is_interrupted:
             logger.warning("Interrupt detected after API call, stopping before creating sample.")
             break

        if retrieved_contexts is not None and model_response is not None:
            try:
                sample = SingleTurnSample(
                    user_input=question,
                    retrieved_contexts=retrieved_contexts,
                    response=model_response,
                    reference=ground_truth_answer,
                )
                processed_samples_dict[item_id] = sample
                logger.info(f"Created and added sample for item {item_id}")
            except Exception as e:
                 logger.error(f"Error creating SingleTurnSample for item {item_id}: {e}")
                 logger.warning(f"Skipping item {item_id} due to sample creation error.")
        else:
            logger.warning(f"Skipping item {item_id} due to API query failure or response parsing error.")


def load_input_data(jsonl_file_path: str) -> list[dict]:
    """Loads data from a JSON Lines file (remains the same)."""
    data = []
    try:
        with open(jsonl_file_path, 'r', encoding='utf-8') as fp:
            for i, line in enumerate(fp):
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.error(f"Error decoding JSON on line {i+1} in {jsonl_file_path}: {e}")
                    raise
        logger.info(f"Successfully loaded {len(data)} items from {jsonl_file_path}")
        return data
    except FileNotFoundError:
        logger.error(f"Input file not found: {jsonl_file_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to read input file {jsonl_file_path}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate RAGAS EvaluationDataset using a dictionary for progress, with interruption handling and resume capability.")
    parser.add_argument("--input-file", type=str, required=True, help="Path to input JSON Lines (.jsonl) file.")
    parser.add_argument("--output-file", type=str, required=True, help="Path for output/progress pickle (.pkl) file.")
    args = parser.parse_args()

    output_pickle_path = args.output_file
    signal.signal(signal.SIGINT, save_progress_and_exit)

    logger.info("Starting RAGAS dataset creation process...")
    logger.info(f"Input file: {args.input_file}")
    logger.info(f"Output file: {args.output_file}")

    if os.path.exists(output_pickle_path):
        logger.info(f"Output file '{output_pickle_path}' found. Attempting to load previous progress.")
        try:
            with open(output_pickle_path, "rb") as f:
                loaded_data = pickle.load(f)

            if isinstance(loaded_data, dict):
                 if all(isinstance(s, SingleTurnSample) for s in loaded_data.values()):
                      processed_samples_dict = loaded_data 
                      logger.info(f"Successfully loaded progress for {len(processed_samples_dict)} items from previous run.")
                 else:
                      logger.warning("Loaded pickle file contains a dictionary, but values are not SingleTurnSample objects. Starting fresh.")
                      processed_samples_dict = {} 
            elif isinstance(loaded_data, EvaluationDataset):
                 logger.info("Output file contains a completed EvaluationDataset. No processing needed.")
                 logger.info("If you want to re-process, please delete or rename the existing output file.")
                 sys.exit(0) 
            else:
                logger.warning(f"Output file exists but contains unexpected data type ({type(loaded_data)}). Starting fresh.")
                processed_samples_dict = {}
        except (pickle.UnpicklingError, EOFError, FileNotFoundError, Exception) as e:
            logger.error(f"Error loading progress from '{output_pickle_path}': {e}. Starting fresh.")
            processed_samples_dict = {}
    else:
        logger.info(f"No existing output file found at '{output_pickle_path}'. Starting fresh.")


    all_input_data = load_input_data(args.input_file)
    if not all_input_data:
         logger.error("No valid data loaded from input file. Exiting.")
         sys.exit(1)


    processed_ids = set(processed_samples_dict.keys()) # Get IDs from the loaded dict
    if processed_ids:
        logger.info(f"Identified {len(processed_ids)} processed item IDs from loaded progress.")

    items_to_process = []
    for i, item in enumerate(all_input_data):
        item_id = get_item_id(item, i) # Get the consistent ID
        if item_id not in processed_ids:
            items_to_process.append(item) # Keep the original item dict

    if not items_to_process:
        if processed_samples_dict:
             logger.info("All items from input file have already been processed based on loaded progress.")
        else:
             logger.info("No items found in input file to process.")
    else:
        logger.info(f"{len(items_to_process)} items remain to be processed.")
        process_items(items_to_process, all_input_data) # Modifies global processed_samples_dict

    if not is_interrupted:
        logger.info("Processing loop completed without interruption.")
        if processed_samples_dict:
             try:

                 final_samples_list = list(processed_samples_dict.values())


                 evaluation_dataset = EvaluationDataset(samples=final_samples_list)
                 logger.info(f"Created final EvaluationDataset with {len(evaluation_dataset.samples)} samples.")

                 # Save the EvaluationDataset, overwriting progress file
                 with open(output_pickle_path, "wb") as f:
                     pickle.dump(evaluation_dataset, f)
                 logger.info(f"Final EvaluationDataset successfully saved to '{output_pickle_path}'")
             except Exception as e:
                 logger.error(f"Failed to create or save final EvaluationDataset: {e}")
        else:
             logger.info("No samples were processed or loaded. Nothing to save.")
    else:
        logger.info("Script execution was interrupted. Progress may have been saved.")

    logger.info("Script finished.")
