#!/bin/bash
#
# Download Perception Test Videos for Multiple-Choice QA
#
# This script downloads the validation videos from Google Cloud Storage.
# Base URL: https://storage.googleapis.com/dm-perception-test/zip_data/
#
# For multiple-choice QA, we need:
# - valid_videos.zip (70.2 GB)
# - mc_question_valid_annotations.zip (200 KB)
#

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
BASE_URL="https://storage.googleapis.com/dm-perception-test/zip_data"
OUTPUT_DIR="./perceptiontest_videos"
TEMP_DIR="./perceptiontest_downloads"

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}Perception Test Video Downloader${NC}"
echo -e "${GREEN}======================================${NC}"
echo ""

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$TEMP_DIR"

echo -e "${YELLOW}Download options:${NC}"
echo "1. Full validation set (70.2 GB) - All 5,260 videos"
echo "2. Grounded QA subset (19.3 GB) - Subset for grounded QA"
echo "3. Sample videos (214.9 MB) - Small sample for testing"
echo ""
read -p "Choose option [1-3]: " choice

case $choice in
    1)
        echo -e "\n${GREEN}Downloading full validation set (70.2 GB)...${NC}"
        FILE="valid_videos.zip"
        SIZE="70.2 GB"
        ;;
    2)
        echo -e "\n${GREEN}Downloading grounded QA subset (19.3 GB)...${NC}"
        FILE="grounded_question_valid_videos.zip"
        SIZE="19.3 GB"
        ;;
    3)
        echo -e "\n${GREEN}Downloading sample videos (214.9 MB)...${NC}"
        FILE="sample_videos.zip"
        SIZE="214.9 MB"
        ;;
    *)
        echo -e "${RED}Invalid option${NC}"
        exit 1
        ;;
esac

echo -e "${YELLOW}This will download $SIZE of data.${NC}"
echo -e "Output directory: $OUTPUT_DIR"
echo ""
read -p "Continue? [y/N]: " confirm

if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "Download cancelled."
    exit 0
fi

# Download with wget (with resume support)
echo -e "\n${GREEN}Starting download...${NC}"
DOWNLOAD_URL="$BASE_URL/$FILE"

if command -v wget &> /dev/null; then
    wget -c "$DOWNLOAD_URL" -O "$TEMP_DIR/$FILE"
elif command -v curl &> /dev/null; then
    curl -L -C - "$DOWNLOAD_URL" -o "$TEMP_DIR/$FILE"
else
    echo -e "${RED}Error: Neither wget nor curl is installed.${NC}"
    echo "Please install wget: sudo apt-get install wget"
    exit 1
fi

# Verify download
if [ ! -f "$TEMP_DIR/$FILE" ]; then
    echo -e "${RED}Error: Download failed!${NC}"
    exit 1
fi

echo -e "\n${GREEN}Download complete! Extracting...${NC}"

# Extract videos
unzip -q "$TEMP_DIR/$FILE" -d "$OUTPUT_DIR"

# Count extracted videos
VIDEO_COUNT=$(find "$OUTPUT_DIR" -name "*.mp4" -o -name "*.avi" | wc -l)

echo -e "\n${GREEN}======================================${NC}"
echo -e "${GREEN}Success!${NC}"
echo -e "${GREEN}======================================${NC}"
echo -e "Extracted $VIDEO_COUNT videos to: $OUTPUT_DIR"
echo ""
echo -e "${YELLOW}Next steps:${NC}"
echo "1. Run quick test:"
echo "   python test_perceptiontest_quick.py"
echo ""
echo "2. Run full evaluation:"
echo "   python run_perceptiontest.py --config mc_question_val --max_videos 10"
echo ""

# Cleanup option
read -p "Delete downloaded zip file to save space? [y/N]: " cleanup
if [[ "$cleanup" =~ ^[Yy]$ ]]; then
    rm "$TEMP_DIR/$FILE"
    echo "Cleaned up zip file."
fi

echo -e "\n${GREEN}Ready to run!${NC}"
