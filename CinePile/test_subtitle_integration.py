#!/usr/bin/env python3
"""
Test subtitle integration by running a sample question that requires dialogue.
"""

import os
import sys
import json
import asyncio

# Set working directory to a video with subtitles
test_video_dir = "/resource/CinePile/CinePile/results/duU5cdQtpSE"
os.chdir(test_video_dir)

# Import after changing directory
sys.path.insert(0, '/resource/CinePile')
from os_model_tools import Pipeline, query_model_iterative

async def test_dialogue_integration():
    """Test the dialogue integration with a question that requires character names."""

    # This question asks about a character "Darren" which should be in the dialogue
    test_question = """What action does Darren take after observing the broken sensor?

Options:
A. Calls for help
B. Repairs it
C. Panics
D. Ignores it
E. Suggests next steps

Answer with a single letter."""

    print("="*80)
    print("Testing Subtitle Integration")
    print("="*80)
    print(f"\nTest Question: {test_question}")
    print(f"\nWorking directory: {os.getcwd()}")

    # Check if dialogue file exists
    dialogue_file = "captions/dialogue_transcript.txt"
    if os.path.exists(dialogue_file):
        print(f"✓ Dialogue file found: {dialogue_file}")
        with open(dialogue_file, 'r') as f:
            dialogue_preview = f.read()[:300]
        print(f"\nDialogue preview:\n{dialogue_preview}...")
    else:
        print(f"✗ Dialogue file NOT found: {dialogue_file}")
        return

    print("\n" + "="*80)
    print("Running OS Model with dialogue support...")
    print("="*80 + "\n")

    # Create pipeline
    model = Pipeline(
        llm_model_name="deepseek-ai/DeepSeek-V3.1",
        vlm_model_name="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        max_num_iterations=10
    )

    # Run the model
    try:
        answer = await query_model_iterative(model, test_question)

        print("\n" + "="*80)
        print("RESULT")
        print("="*80)
        print(f"Final Answer: {answer}")

        # Check if dialogue was used
        messages_str = str(model.messages)
        dialogue_used = "read_dialogue" in messages_str.lower() or "dialogue" in messages_str.lower()

        print(f"\nDialogue tool used: {dialogue_used}")

        if dialogue_used:
            print("✓ SUCCESS: Model used dialogue transcript!")
        else:
            print("⚠ WARNING: Model did not use dialogue transcript")

        # Save full conversation for analysis
        with open("/resource/CinePile/test_conversation.json", "w") as f:
            json.dump(model.messages, f, indent=2)
        print(f"\nFull conversation saved to: /resource/CinePile/test_conversation.json")

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_dialogue_integration())
