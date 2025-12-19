#!/usr/bin/env python3
"""
Re-embed all video captions using open-source sentence-transformers
"""

import json
import sys
from pathlib import Path
import asyncio

# Add parent scripts directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from search_frame_captions import embed_query


async def re_embed_video(video_path: Path):
    """Re-embed captions for a single video using sentence-transformers"""

    video_id = video_path.name

    # Check for existing embeddings
    embeddings_file = video_path / "captions" / "frame_captions_enriched_embeddings.jsonl"
    captions_file = video_path / "captions" / "frame_captions_enriched.json"

    if not captions_file.exists():
        print(f"  ⊗ {video_id}: No enriched captions found, skipping")
        return None

    # Check if already has open-source embeddings
    output_file = video_path / "captions" / "frame_captions_enriched_embeddings_sbert.jsonl"
    if output_file.exists():
        print(f"  ✓ {video_id}: Already has open-source embeddings")
        return video_id

    print(f"  → {video_id}: Re-embedding with sentence-transformers...")

    try:
        # Load captions
        with open(captions_file, 'r') as f:
            captions = json.load(f)

        # Import sentence-transformers
        from sentence_transformers import SentenceTransformer
        import numpy as np

        # Load model
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

        # Extract texts to embed
        texts = [cap.get('caption', '') for cap in captions]

        if not texts:
            print(f"  ⊗ {video_id}: No captions to embed")
            return None

        # Embed all captions
        print(f"    Embedding {len(texts)} captions...")
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        # Write embeddings to JSONL
        with open(output_file, 'w') as f:
            for cap, emb in zip(captions, embeddings):
                record = {
                    'id': cap.get('id', ''),
                    'text': cap.get('caption', ''),
                    'embedding': emb.tolist()
                }
                f.write(json.dumps(record) + '\n')

        print(f"  ✓ {video_id}: Re-embedded successfully ({len(texts)} captions)")
        return video_id

    except Exception as e:
        print(f"  ✗ {video_id}: Error - {e}")
        import traceback
        traceback.print_exc()
        return None


async def main():
    print("="*80)
    print("Re-embedding LongVideoBench Videos with Sentence-Transformers")
    print("="*80)

    results_dir = Path("/resource/longvideobench_results")

    # Find all video directories
    video_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
    print(f"\nFound {len(video_dirs)} video directories")
    print()

    # Re-embed each video
    success_count = 0
    for i, video_dir in enumerate(sorted(video_dirs), 1):
        print(f"[{i}/{len(video_dirs)}] Processing {video_dir.name}")
        result = await re_embed_video(video_dir)
        if result:
            success_count += 1

    print()
    print("="*80)
    print(f"Re-embedding Complete: {success_count}/{len(video_dirs)} videos")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
