#!/usr/bin/env python3
"""
Download Perception Test videos from Google Cloud Storage.

Usage:
    python download_videos.py [--option full|grounded|sample]
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path
import urllib.request

def download_with_progress(url, output_path):
    """Download file with progress bar."""
    try:
        from tqdm import tqdm

        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    except ImportError:
        print("Note: Install tqdm for progress bar: pip install tqdm")
        print("Downloading (this may take a while)...")
        urllib.request.urlretrieve(url, filename=output_path)

def extract_with_progress(zip_path, extract_to):
    """Extract zip file with progress."""
    try:
        from tqdm import tqdm

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            members = zip_ref.namelist()
            for member in tqdm(members, desc="Extracting"):
                zip_ref.extract(member, extract_to)
    except ImportError:
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)

def main():
    parser = argparse.ArgumentParser(description='Download Perception Test videos')
    parser.add_argument(
        '--option',
        choices=['full', 'grounded', 'sample'],
        default='sample',
        help='Download option: full (70GB), grounded (19GB), or sample (215MB)'
    )
    parser.add_argument(
        '--output-dir',
        default='./perceptiontest_videos',
        help='Output directory for videos (default: ./perceptiontest_videos)'
    )
    parser.add_argument(
        '--keep-zip',
        action='store_true',
        help='Keep downloaded zip file after extraction'
    )

    args = parser.parse_args()

    # Configuration
    BASE_URL = "https://storage.googleapis.com/dm-perception-test/zip_data"

    options = {
        'full': {
            'file': 'valid_videos.zip',
            'size': '70.2 GB',
            'description': 'Full validation set - All 5,260 videos'
        },
        'grounded': {
            'file': 'grounded_question_valid_videos.zip',
            'size': '19.3 GB',
            'description': 'Grounded QA subset'
        },
        'sample': {
            'file': 'sample_videos.zip',
            'size': '214.9 MB',
            'description': 'Small sample for testing'
        }
    }

    selected = options[args.option]

    print("="*80)
    print("Perception Test Video Downloader")
    print("="*80)
    print(f"\nOption: {selected['description']}")
    print(f"Size: {selected['size']}")
    print(f"Output: {args.output_dir}")
    print()

    # Confirm download
    if args.option == 'full':
        print("⚠️  WARNING: This will download 70.2 GB of data!")
        confirm = input("Continue? [y/N]: ")
        if confirm.lower() != 'y':
            print("Download cancelled.")
            return

    # Create directories
    output_dir = Path(args.output_dir)
    temp_dir = Path('./perceptiontest_downloads')
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Download
    zip_file = selected['file']
    download_url = f"{BASE_URL}/{zip_file}"
    zip_path = temp_dir / zip_file

    print(f"\n📥 Downloading from: {download_url}")
    print(f"   Saving to: {zip_path}")
    print()

    try:
        download_with_progress(download_url, str(zip_path))
        print("\n✅ Download complete!")
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nTroubleshooting:")
        print("1. Check internet connection")
        print("2. Try using the bash script: ./download_videos.sh")
        print("3. Manual download: " + download_url)
        sys.exit(1)

    # Extract
    print(f"\n📦 Extracting videos to: {output_dir}")
    try:
        extract_with_progress(str(zip_path), str(output_dir))
        print("\n✅ Extraction complete!")
    except Exception as e:
        print(f"\n❌ Extraction failed: {e}")
        sys.exit(1)

    # Count videos
    video_files = list(output_dir.glob("**/*.mp4")) + list(output_dir.glob("**/*.avi"))
    video_count = len(video_files)

    print("\n" + "="*80)
    print("✅ Success!")
    print("="*80)
    print(f"Extracted {video_count} videos to: {output_dir}")
    print()
    print("Next steps:")
    print("  1. Quick test (2 videos):")
    print("     python test_perceptiontest_quick.py")
    print()
    print("  2. Full evaluation (10 videos):")
    print("     python run_perceptiontest.py --config mc_question_val --max_videos 10")
    print()

    # Cleanup
    if not args.keep_zip:
        print(f"\n🗑️  Removing zip file to save space...")
        zip_path.unlink()
        print(f"   Deleted: {zip_path}")

    print("\n🎉 Ready to run!")

if __name__ == "__main__":
    main()
