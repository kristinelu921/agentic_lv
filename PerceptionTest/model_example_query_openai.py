#!/usr/bin/env python3

import base64
import time
import os
from openai import OpenAI, AsyncOpenAI
import json
import asyncio

# Initialize client with API key
with open("env.json", "r") as f:
    env_data = json.load(f)
    openai_key = env_data.get("openai_key", "")

if not openai_key:
    raise ValueError("openai_key not found in env.json")

os.environ['OPENAI_API_KEY'] = openai_key
client_openai = OpenAI(api_key=openai_key)

def log(message, file_title):
    if not os.path.exists(file_title):
        os.makedirs(file_title)
    else:
        with open(f"{file_title}/log.log", "a") as f:
            f.write(message + "\n")

def encode_image_base64(image_path):
    """Encode image to base64 for OpenAI API"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

async def query_vlm(model, image_paths, query, max_retries=20, batch_size=30):
    """Query OpenAI GPT-4o (vision) about frames with retry logic"""
    grouped_response = []
    failed_images = []
    print("="*10 + " Querying OpenAI VLM " + "="*10 + f"for {len(image_paths)} images...")

    # Create async client
    async_client = AsyncOpenAI(api_key=openai_key)

    # Process in batches to avoid overwhelming the API
    for batch_start in range(0, len(image_paths), batch_size):
        batch_end = min(batch_start + batch_size, len(image_paths))
        batch_images = image_paths[batch_start:batch_end]

        # Create tasks for concurrent processing
        tasks = []
        for image_path in batch_images:
            if not os.path.exists(image_path):
                print(f"Warning: Image file not found: {image_path}")
                failed_images.append({
                    'path': image_path,
                    'error': 'File not found'
                })
                continue

            task = asyncio.create_task(_query_single_image(
                async_client, model, image_path, query, max_retries
            ))
            tasks.append((image_path, task))

        # Wait for all tasks in batch with timeout
        for image_path, task in tasks:
            try:
                response = await asyncio.wait_for(task, timeout=60)
                if response:
                    grouped_response.append(response)
            except asyncio.TimeoutError:
                print(f"Timeout for {image_path}")
                failed_images.append({
                    'path': image_path,
                    'error': 'Timeout after 60s'
                })
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                failed_images.append({
                    'path': image_path,
                    'error': str(e)
                })

    if failed_images:
        print(f"\nFailed to process {len(failed_images)} images:")
        for fail in failed_images[:5]:
            print(f"  - {fail['path']}: {fail['error']}")
        if len(failed_images) > 5:
            print(f"  ... and {len(failed_images) - 5} more")

    if not grouped_response:
        return "No successful VLM responses"

    # Combine responses
    combined = "\n\n".join([f"Frame {i+1}: {resp}" for i, resp in enumerate(grouped_response)])
    condensed = await _condense_response(async_client, model, combined, query)

    print("CONDENSED RESPONSE: ", condensed[:100] + "...")
    return condensed

async def _query_single_image(client, model, image_path, query, max_retries):
    """Query a single image with retry logic"""
    for attempt in range(max_retries):
        try:
            # Encode image to base64
            base64_image = encode_image_base64(image_path)

            # GPT-5+ uses max_completion_tokens
            if model.startswith(("gpt-5", "o1", "o3", "o4")):
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": query},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_completion_tokens=500
                )
            else:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": query},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=500
                )

            return response.choices[0].message.content

        except Exception as e:
            error_msg = str(e)
            if "rate_limit" in error_msg.lower():
                wait_time = min(2 ** attempt, 30)
                print(f"Rate limit hit, waiting {wait_time}s...")
                await asyncio.sleep(wait_time)
            elif attempt < max_retries - 1:
                await asyncio.sleep(1)
            else:
                raise

    return None

async def _condense_response(client, model, combined_response, original_query):
    """Condense multiple frame responses into a coherent summary"""
    condense_prompt = f"""You are analyzing multiple video frames. Here are the individual frame analyses:

{combined_response}

Original question: {original_query}

Please provide a concise, coherent summary that:
1. Synthesizes information across all frames
2. Directly answers the original question
3. Notes any patterns or changes across frames
4. Keeps it under 300 words

Summary:"""

    try:
        # GPT-5+ uses max_completion_tokens
        if model.startswith(("gpt-5", "o1", "o3", "o4")):
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": condense_prompt}],
                max_completion_tokens=500
            )
        else:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": condense_prompt}],
                max_tokens=500
            )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error condensing response: {e}")
        return combined_response

async def query_model(model, messages, max_retries=15, temperature=0.0):
    """Query OpenAI LLM with retry logic"""
    async_client = AsyncOpenAI(api_key=openai_key)

    for attempt in range(max_retries):
        try:
            # GPT-5+ and o-series models use max_completion_tokens
            if model.startswith(("gpt-5", "o1", "o3", "o4")):
                response = await async_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_completion_tokens=2000
                )
            else:
                response = await async_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2000
                )
            return response.choices[0].message.content

        except Exception as e:
            error_msg = str(e)
            if "rate_limit" in error_msg.lower():
                wait_time = min(2 ** attempt, 30)
                print(f"Rate limit hit, waiting {wait_time}s...")
                await asyncio.sleep(wait_time)
            elif attempt < max_retries - 1:
                await asyncio.sleep(1)
            else:
                raise

    return None

# Synchronous wrappers for backward compatibility
def query_model_sync(model, messages, max_retries=15, temperature=0.0):
    """Synchronous wrapper for query_model"""
    return asyncio.run(query_model(model, messages, max_retries, temperature))

def query_vlm_sync(model, image_paths, query, max_retries=20, batch_size=30):
    """Synchronous wrapper for query_vlm"""
    return asyncio.run(query_vlm(model, image_paths, query, max_retries, batch_size))

# Aliases for compatibility - convert string prompts to messages format
async def query_llm_async(model, prompt, max_retries=15, temperature=0.0):
    """Wrapper that converts string prompt to messages array for OpenAI API"""
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = prompt
    return await query_model(model, messages, max_retries, temperature)

def query_llm(model, prompt, max_retries=15, temperature=0.0):
    """Synchronous wrapper that converts string prompt to messages array"""
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = prompt
    return asyncio.run(query_model(model, messages, max_retries, temperature))
