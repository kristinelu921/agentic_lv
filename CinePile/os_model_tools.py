from model_example_query import query_vlm, query_llm
from search_frame_captions import search_captions
from prompts import initial_prompt, followup_prompt, finish_prompt

import json
import os
from together import Together
from google import genai
import asyncio

# Load global summary from file
def load_global_summary():
    """Load the global summary from the captions directory."""
    global_summary_path = "captions/global_summary.txt"
    if os.path.exists(global_summary_path):
        with open(global_summary_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "No global summary available."

global_summary = load_global_summary()

# Load API keys from env.json (try multiple locations)
env_paths = [
    "/resource/CinePile/env.json",
    "/resource/claude_runs/1qtest/env.json",
    "env.json"
]

env_data = None
for env_path in env_paths:
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            env_data = json.load(f)
        break

if not env_data:
    raise FileNotFoundError("Could not find env.json in any expected location")

together_key_PRIV = env_data["together_key"]
gemini_key_PRIV = env_data.get("gemini_key", "")

os.environ['TOGETHER_API_KEY'] = together_key_PRIV
os.environ['GEMINI_API_KEY'] = gemini_key_PRIV
client_together = Together()
client = genai.Client(api_key=gemini_key_PRIV)

# Define the tools available for the model
tools = [
    {
        "type": "function",
        "function": {
            "name": "vlm_query",
            "description": "Query a Vision Language Model to analyze specific frames from the video",
            "parameters": {
                "type": "object",
                "properties": {
                    "frames": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of frame paths to analyze (e.g., ['frames/frame_0100.jpg', 'frames/frame_0200.jpg'])"
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The prompt/question to ask about the frames"
                    }
                },
                "required": ["frames", "prompt"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "caption_search",
            "description": "Search through video frame captions to find relevant scenes",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant frame captions"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_dialogue",
            "description": "Read the dialogue transcript from the video. This contains all spoken words, character names, and conversations. Use this to find what characters say, identify character names, and understand verbal interactions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_term": {
                        "type": "string",
                        "description": "Optional: A character name, keyword, or phrase to search for in the dialogue. Leave empty to read the full transcript."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "final_answer",
            "description": "Provide the final answer to the question",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The final answer to the question"
                    }
                },
                "required": ["answer"]
            }
        }
    }
]

class Pipeline:
    def __init__(self, llm_model_name, vlm_model_name, max_num_iterations=10):
        # Store model names
        self.llm_model_name = llm_model_name
        self.vlm_model_name = vlm_model_name
        
        # Create client objects with model names embedded
        self.llm = llm_model_name
        self.vlm = vlm_model_name
        
        self.max_num_iterations = max_num_iterations
        self.scratchpad = []
        self.messages = []
    
    def llm_query_with_tools(self, messages, tools=None, tool_choice=None):
        """Query LLM with tool calling support"""
        try:
            kwargs = {
                "model": self.llm,
                "messages": messages,
                "stream": False
            }
            
            if tools:
                kwargs["tools"] = tools
            if tool_choice:
                kwargs["tool_choice"] = tool_choice
                
            response = client_together.chat.completions.create(**kwargs)
            return response
        except Exception as e:
            print(f"Error querying {self.llm}: {e}")
            return None
    
    def llm_query(self, prompt):
        return query_llm(self.llm, prompt)
    
    async def vlm_query(self, image_paths, prompt):
        return await query_vlm(self.vlm, image_paths, prompt)
        

async def query_model_iterative(model, question):
    """Iteratively query any open-source model to answer questions about video
    
    Args:
        question: The question to answer
        model: Pipeline object with LLM and VLM models
        max_num_iterations: Maximum iterations for reasoning
    """
    question = question.strip()
    
    # Initialize conversation with system and user messages
    conversation_messages = [
        {
            "role": "system",
            "content": "You are an expert at reasoning and tool-using, with the goal of answering this question about a long video. You have access to: (1) dialogue transcripts with all spoken words and character names, (2) visual frame captions for scene search, and (3) VLM analysis of specific frames. You should be SUPER PICKY about your findings, NOT make assumptions, and always bias towards gathering more evidence before executing a final answer. Use EXACT evidence only. IMPORTANT: If a question mentions character names or dialogue, read the dialogue transcript first."
        },
        {
            "role": "user",
            "content": f"\nHere is a global summary of the video for general context: {global_summary}\n\nYour question is this: {question}\n\n{initial_prompt(question)}"
        }
    ]
    
    model.messages = conversation_messages.copy()
    
    for i in range(model.max_num_iterations):
        print("="*60 + f" Iteration {i} " + "="*60)
        
        # Query the model with tools
        response = model.llm_query_with_tools(
            messages=conversation_messages,
            tools=tools,
            tool_choice="auto"  # Let the model decide which tool to use
        )
        
        if not response:
            print(f"Failed to get response at iteration {i+1}")
            continue
        
        # Get the assistant's message
        assistant_message = response.choices[0].message
        conversation_messages.append(assistant_message.model_dump())
        model.messages.append(assistant_message.model_dump())
        
        # Check if the model wants to call a tool
        if assistant_message.tool_calls:
            for tool_call in assistant_message.tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                print(f"Tool call: {function_name}")
                print(f"Arguments: {function_args}")
                
                # Execute the appropriate tool
                if function_name == "vlm_query":
                    print("="*60 + " Querying VLM " + "="*60)
                    frames = function_args.get("frames", [])
                    prompt = f"Here is a global summary of the video for general context: {global_summary}\n{function_args.get('prompt', '')}"
                    print(f"PROMPT: {prompt}")
                    
                    retrieved_info = await model.vlm_query(frames, prompt)
                    tool_result = json.dumps(retrieved_info) if retrieved_info else "Failed to query VLM"
                    
                    # Add tool response to conversation
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result
                    }
                    conversation_messages.append(tool_message)
                    model.messages.append(tool_message)
                    
                elif function_name == "caption_search":
                    search_query = function_args.get("query", "")
                    print(f"Caption search query: {search_query}")

                    # search_captions signature: (vid_path, question_uid, query, embeddings_path, topk=30)
                    # It's async so we need to await it
                    retrieved_info = await search_captions(
                        vid_path=".",  # Current directory
                        question_uid=f"temp_{i}",  # Temporary UID for this iteration
                        query=search_query,
                        embeddings_path="captions/frame_captions_sorted_embeddings.jsonl",
                        topk=30
                    )

                    # Convert list results to string
                    if isinstance(retrieved_info, list):
                        retrieved_info = json.dumps(retrieved_info, indent=2)

                    # Add tool response to conversation
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": retrieved_info
                    }
                    conversation_messages.append(tool_message)
                    model.messages.append(tool_message)

                elif function_name == "read_dialogue":
                    search_term = function_args.get("search_term", "")
                    print(f"Reading dialogue transcript (search: '{search_term}')")

                    # Read the dialogue transcript
                    dialogue_file = "captions/dialogue_transcript.txt"
                    if os.path.exists(dialogue_file):
                        with open(dialogue_file, 'r', encoding='utf-8') as f:
                            dialogue_content = f.read()

                        # If search term provided, filter relevant lines
                        if search_term:
                            lines = dialogue_content.split('\n')
                            relevant_lines = [line for line in lines if search_term.lower() in line.lower()]
                            if relevant_lines:
                                retrieved_info = f"Dialogue lines matching '{search_term}':\n" + '\n'.join(relevant_lines[:50])
                            else:
                                retrieved_info = f"No dialogue lines found matching '{search_term}'. Full transcript:\n{dialogue_content}"
                        else:
                            retrieved_info = dialogue_content
                    else:
                        retrieved_info = "No dialogue transcript available for this video."

                    # Add tool response to conversation
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": retrieved_info
                    }
                    conversation_messages.append(tool_message)
                    model.messages.append(tool_message)

                elif function_name == "final_answer":
                    # Return the final answer
                    final_answer = function_args.get("answer", "")
                    print(f"Final answer: {final_answer}")
                    
                    with open("scratchpad.txt", "w") as f:
                        f.write(str(model.messages))
                    
                    return final_answer
                
                # Add a follow-up prompt after tool execution
                if function_name in ["vlm_query", "caption_search", "read_dialogue"]:
                    followup_msg = {
                        "role": "user",
                        "content": followup_prompt(model.messages, question)
                    }
                    conversation_messages.append(followup_msg)
                    model.messages.append(followup_msg)
        
        else:
            # No tool calls, model just responded with text
            print(f"Model response: {assistant_message.content}")
    
    # If we've exhausted iterations, get a final answer
    final_prompt_msg = {
        "role": "user",
        "content": finish_prompt(model.messages)
    }
    conversation_messages.append(final_prompt_msg)
    
    final_response = model.llm_query_with_tools(
        messages=conversation_messages,
        tools=[tools[2]],  # Only provide final_answer tool
        tool_choice={"type": "function", "function": {"name": "final_answer"}}
    )
    
    if final_response and final_response.choices[0].message.tool_calls:
        tool_call = final_response.choices[0].message.tool_calls[0]
        function_args = json.loads(tool_call.function.arguments)
        final_answer = function_args.get("answer", "Could not determine answer")
    else:
        final_answer = model.llm_query(finish_prompt(model.messages))
    
    with open("scratchpad.txt", "w") as f:
        f.write(str(model.messages))
    
    return final_answer


def query_model_simple(prompt, model_name="meta-llama/Llama-3.3-70B-Instruct-Turbo", **kwargs):
    """Simple wrapper to query any open-source model directly
    
    Args:
        prompt: The prompt to send
        model_name: The model to use. Options include:
            - "meta-llama/Llama-3.3-70B-Instruct-Turbo"
            - "deepseek/deepseek-r1-distill-llama-70b"
            - "Qwen/Qwen2.5-72B-Instruct-Turbo"
            - "mistralai/Mixtral-8x7B-Instruct-v0.1"
            - "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO"
            - "cognitivecomputations/dolphin-2.5-mixtral-8x7b"
            - "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo"
        **kwargs: Additional arguments (max_tokens, temperature)
    """
    return query_llm(model_name, prompt, **kwargs)


if __name__ == "__main__":
    model = Pipeline("Qwen/Qwen2.5-7B-Instruct-Turbo", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
    question = "What is the protagonist primary objective at the spring?\n(A) Sleep\n(B) Drink some water\n(C) Wash clothes\n(D) Take a bath"
    answer = asyncio.run(query_model_iterative(model, question))
    print(answer)
    with open("messages.txt", "w") as f:
        f.write(str(model.messages))