"""
LongVideoBench-specific OS Model wrapper
This module wraps the base OS model to use enriched embeddings with subtitles.
"""

import sys
import os
from pathlib import Path

# Add parent scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from model_example_query import query_vlm, query_llm, query_llm_async
from search_frame_captions import batch_embed_query_async, search_captions
from prompts import initial_prompt, followup_prompt, response_parsing_prompt, finish_prompt, reformat_answers
import math
import json
from together import AsyncTogether, Together


def log(message, file_title):
    """Log message to file"""
    if not os.path.exists(file_title):
        os.makedirs(file_title)
    with open(f"{file_title}/log.log", "a") as f:
        f.write(message + "\n")


class LVBPipeline:
    """LongVideoBench Pipeline - uses enriched captions with subtitles"""

    def __init__(self, llm_model_name, vlm_model_name):
        """
        Initialize the pipeline with model names.

        Args:
            llm_model_name: Name of the LLM model to use
            vlm_model_name: Name of the VLM model to use
        """
        self.llm_model = llm_model_name
        self.vlm_model = vlm_model_name
        self.messages = []

    async def llm_query_async(self, prompt, max_tokens=2000, temp=0.4):
        """Query LLM asynchronously"""
        return await query_llm_async(prompt, model=self.llm_model, max_tokens=max_tokens, temp=temp)

    async def vlm_query_async(self, prompt, img_paths, max_tokens=2000, temp=0.4):
        """Query VLM asynchronously"""
        return await query_vlm(prompt, img_paths, model=self.vlm_model, max_tokens=max_tokens, temp=temp)


async def query_model_iterative_with_retry(
    model,
    question,
    question_uid,
    vid_path,
    answers_file,
    max_iterations=15,
    timeout=180
):
    """
    LongVideoBench version: Uses enriched embeddings with subtitle integration

    Main iterative reasoning loop that queries the model and processes tools.
    This is a modified version that uses enriched captions (with subtitles).

    Args:
        model: LVBPipeline instance
        question: The question to answer
        question_uid: Unique identifier for this question
        vid_path: Path to video directory
        answers_file: Path to save answers
        max_iterations: Maximum number of reasoning iterations
        timeout: Timeout in seconds

    Returns:
        Answer dictionary or error status
    """
    import asyncio
    from os_model import parse_tool_response, parse_final_answer, save_answer

    # Initialize with question
    model.messages = []
    prompt = initial_prompt(question)

    for iteration in range(max_iterations):
        try:
            message = f"\n{'='*60}\nIteration {iteration + 1}/{max_iterations}\n{'='*60}"
            log(message, f"logs/log_video_{vid_path}_{question_uid}")
            print(message)

            # Get LLM response
            response = await asyncio.wait_for(
                model.llm_query_async(prompt, max_tokens=4000, temp=0.4),
                timeout=timeout
            )

            if not response:
                print(f"No response from LLM in iteration {iteration + 1}")
                continue

            message = f"LLM Response:\n{response}"
            log(message, f"logs/log_video_{vid_path}_{question_uid}")

            # Try to parse as JSON tool call
            parsed_response = parse_tool_response(response)

            if not parsed_response or not parsed_response.get("tool"):
                print(f"No valid tool found in iteration {iteration + 1}")
                model.messages.append({"role": "assistant", "content": response})
                prompt = followup_prompt(model.messages, question)
                continue

            tool = parsed_response.get("tool")
            message = f"Tool selected: {tool}"
            log(message, f"logs/log_video_{vid_path}_{question_uid}")
            print(f"Tool: {tool}")

            # Handle FINAL_ANSWER
            if tool == "FINAL_ANSWER":
                model.messages.append({"role": "assistant", "content": response})
                final_answer = parse_final_answer(response, parsed_response, question_uid, question)

                if final_answer:
                    # Save answer
                    save_answer(answers_file, final_answer)
                    return final_answer

                print("Failed to parse FINAL_ANSWER, continuing...")
                prompt = followup_prompt(model.messages, question)
                continue

            # Handle VLM_QUERY
            elif tool == "VLM_QUERY":
                frames_to_query = parsed_response.get("frames_to_query") or parsed_response.get("input")
                vlm_prompt = parsed_response.get("prompt") or parsed_response.get("vlm_prompt")

                if not frames_to_query or not vlm_prompt:
                    print("Warning: Missing frames_to_query or vlm_prompt")
                    continue

                if isinstance(frames_to_query, str):
                    frames_to_query = [frames_to_query]

                # Construct full frame paths
                frame_paths = []
                for frame in frames_to_query:
                    if not frame.startswith("frames/"):
                        frame = f"frames/{frame}"
                    if not frame.endswith(".jpg"):
                        frame = f"{frame}.jpg"
                    full_path = os.path.join(vid_path, frame)
                    if os.path.exists(full_path):
                        frame_paths.append(full_path)

                if not frame_paths:
                    print("Warning: No valid frames found")
                    continue

                message = f"VLM Query: {vlm_prompt}\nFrames: {frame_paths}"
                log(message, f"logs/log_video_{vid_path}_{question_uid}")
                print(f"Querying VLM with {len(frame_paths)} frames...")

                vlm_response = await model.vlm_query_async(vlm_prompt, frame_paths, max_tokens=2000, temp=0.4)

                if vlm_response:
                    message = f"VLM Response: {vlm_response}"
                    log(message, f"logs/log_video_{vid_path}_{question_uid}")
                    model.messages.append({"role": "vlm results", "content": vlm_response})

            # Handle CAPTION_SEARCH (uses enriched embeddings)
            elif tool == "CAPTION_SEARCH":
                search_query = parsed_response.get("input") or parsed_response.get("prompt")
                if isinstance(search_query, list):
                    search_query = search_query[0]
                if not search_query:
                    print("Warning: No search query found in CAPTION_SEARCH")
                    continue

                print("search query from json: ", search_query)
                message = f"Search query: {search_query}"
                log(message, f"logs/log_video_{vid_path}_{question_uid}")

                # **KEY DIFFERENCE**: Use enriched embeddings with subtitles
                embeddings_path = f"{vid_path}/captions/frame_captions_enriched_embeddings.jsonl"

                if not os.path.exists(embeddings_path):
                    print(f"WARNING: Enriched embeddings not found at {embeddings_path}")
                    print("Falling back to regular embeddings...")
                    embeddings_path = f"{vid_path}/captions/frame_captions_sorted_embeddings.jsonl"

                retrieved_info = await search_captions(vid_path, question_uid, search_query, embeddings_path, 30)

                # Convert list results to string
                if isinstance(retrieved_info, list):
                    retrieved_info = json.dumps(retrieved_info, indent=2)
                message = f"Caption search results: {retrieved_info}"
                log(message, f"logs/log_video_{vid_path}_{question_uid}")
                model.messages.append({"role": "caption search results", "content": retrieved_info})

            else:
                message = f"Invalid or unrecognized tool: {parsed_response.get('tool')}"
                log(message, f"logs/log_video_{vid_path}_{question_uid}")
                print(f"Invalid or unrecognized tool: {parsed_response.get('tool')}")
                continue

            # Update prompt for next iteration
            prompt = followup_prompt(model.messages, question)

        except asyncio.TimeoutError:
            print(f"Timeout in iteration {iteration + 1}")
            return {
                "uid": question_uid,
                "question": question,
                "answer": "TIMEOUT",
                "reasoning": f"Request timed out after {timeout} seconds",
                "evidence_frame_numbers": []
            }
        except Exception as e:
            message = f"Error in iteration {iteration + 1}: {e}"
            log(message, f"logs/log_video_{vid_path}_{question_uid}")
            print(f"Error in iteration {iteration + 1}: {e}")
            continue

    # If we've exhausted all iterations without a final answer
    print(f"Max iterations ({max_iterations}) reached without final answer")
    final_prompt = finish_prompt(model.messages)
    final_answer = await model.llm_query_async(final_prompt)

    if not final_answer:
        return {
            "uid": question_uid,
            "question": question,
            "answer": "ERROR",
            "reasoning": "Max iterations reached without answer",
            "evidence_frame_numbers": []
        }

    # Parse the final answer
    parsed = parse_final_answer(final_answer, {"tool": "FINAL_ANSWER"}, question_uid, question)
    if parsed:
        save_answer(answers_file, parsed)
        return parsed

    return {
        "uid": question_uid,
        "question": question,
        "answer": "ERROR",
        "reasoning": "Failed to parse final answer",
        "evidence_frame_numbers": []
    }
