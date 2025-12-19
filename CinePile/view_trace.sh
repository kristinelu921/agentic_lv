#!/bin/bash
# Usage: bash view_trace.sh <video_id> <question_id>
# Example: bash view_trace.sh duU5cdQtpSE q_0

VIDEO_ID=$1
QUESTION_ID=$2

TRACE_FILE="/resource/CinePile/CinePile/results/${VIDEO_ID}/${QUESTION_ID}_os_model.json"

if [ -f "$TRACE_FILE" ]; then
    echo "Viewing trace: $TRACE_FILE"
    cat "$TRACE_FILE" | python3 -m json.tool | less
else
    echo "File not found: $TRACE_FILE"
    echo "Available questions for $VIDEO_ID:"
    ls /resource/CinePile/CinePile/results/${VIDEO_ID}/q_*_os_model.json 2>/dev/null | head -10
fi
