#!/usr/bin/env python3
import argparse
import json
import logging
import pathlib
import pickle
import asyncio
from typing import Dict, List
from tqdm.asyncio import tqdm_asyncio

from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion
from pydantic import ValidationError

logger = logging.getLogger(__name__)


def parse_response(response: ChatCompletion) -> list[str]:
    to_return = []
    for g in response.choices:
        text = g.message.content
        logprob = sum(x.logprob for x in g.logprobs.content)  # type: ignore
        to_return.append((text, logprob))
    texts = [r[0] for r in sorted(to_return, key=lambda tup: tup[1], reverse=True)]
    return texts


async def hyde_batch(
    prev_responses_dict: dict,
    prompts: List[str],
    api_key: str,
    base_url: str,
    model: str = "gpt-3.5-turbo",
    temperature: float = 0.7,
    max_retries: int = 3,
) -> Dict[str, str]:
    semaphore = asyncio.Semaphore(50)

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    system_prompt = {
        "role": "system",
        "content": (
            "You are an advanced AI assistant tasked with generating clear, "
            "accurate, and informative responses in Hungarian."
        ),
    }

    async def _send_request(prompt: str) -> tuple[str, list[str]]:
        user_prompt = (
            "Please write a passage in Hungarian as an answer for the question below:\n"
            f"Question: {prompt}\nPassage:"
        )
        result = (prompt, [])
        for attempt in range(1, max_retries + 1):
            try:
                async with semaphore:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[
                            system_prompt,
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                        top_p=1.0,
                        n=1,
                        logprobs=True,
                        stop="\n\n\n",
                    )
                hydocs = parse_response(response)
                result = (prompt, hydocs)
                break
            except ValidationError as e:
                logger.error(f"[ParseError] Attempt {attempt}/{max_retries} | Prompt: {prompt} | {e}")
                if attempt == max_retries:
                    logger.warning(f"Max retries reached for {prompt}")
            except Exception as e:
                logger.error(f"[OpenAI Error] Attempt {attempt}/{max_retries} | Prompt: {prompt} | {e}")
                if attempt == max_retries:
                    logger.warning(f"Max retries reached for {prompt}")
        return result

    tasks = [
        asyncio.create_task(_send_request(prompt))
        for prompt in prompts
        if prompt not in prev_responses_dict
    ]
    results = await tqdm_asyncio.gather(*tasks)
    for prompt, answer in results:
        if prompt not in prev_responses_dict:
            prev_responses_dict[prompt] = answer
    return prev_responses_dict


def load_questions_from_qa_json(folder_path: str) -> List[str]:
    folder = pathlib.Path(folder_path)
    prompts = []
    for file in folder.glob("*_qa.json"):
        with file.open("r", encoding="utf-8") as f:
            data = json.load(f)
            for qa in data.get("qas", []):
                question = qa.get("question", "").strip()
                if question:
                    prompts.append(question)
    return prompts


async def as_main(input_dir: str, output_file: str, model_name: str, model_link: str):
    prompts = load_questions_from_qa_json(input_dir)
    base_url = model_link

    prev_responses_dict = {}
    responses_file = pathlib.Path(output_file)
    if responses_file.exists():
        logging.info("Found existing response cache.")
        with responses_file.open("rb") as fp:
            prev_responses_dict = pickle.load(fp)

    logger.info(f"Loaded {len(prompts)} questions.")
    logger.info(f"First question: {prompts[0]}")
    
    responses_dict = await hyde_batch(
        prev_responses_dict=prev_responses_dict,
        prompts=prompts,
        api_key="",
        base_url=base_url,
        model=model_name,
        temperature=0.7,
        max_retries=5,
    )

    with open(output_file, "wb") as f:
        pickle.dump(responses_dict, f)
    logging.info(f"✅ Saved {len(responses_dict)} responses to {output_file}")


def main():
    logging.basicConfig(
        format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO
    )

    parser = argparse.ArgumentParser(description="Run HyDE generation on *_qa.json datasets.")
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Directory containing *_qa.json files with a 'qas' list of questions."
    )
    parser.add_argument(
        "--output_file", type=str, required=True,
        help="Path to output pickle file for responses."
    )
    parser.add_argument(
        "--model_name", type=str, required=True,
        help="Name of the model in the inference server.")
    parser.add_argument(
        "--model_link", type=str, required=True,
        help="URL to the OpenAI-style inference server.")
    args = parser.parse_args()

    asyncio.run(as_main(args.input_dir, args.output_file, args.model_name, args.model_link))


if __name__ == "__main__":
    main()
