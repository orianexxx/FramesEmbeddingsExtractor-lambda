#!/usr/bin/env python3
###############################################################################
# test.py – Local smoke tests for the “embed‑one” Lambda
#
# Prerequisites
# ─────────────
# 1.  Export or source your .env (same vars the Lambda uses):
#       export $(grep -v '^#' .env | xargs)
#
# 2.  Your AWS CLI default profile *must* have:
#       • s3:GetObject on $S3_BUCKET_FRAMES
#       • bedrock:InvokeModel on Titan G1
#       • aoss:APIAccessAll (or equivalent read/write) on the collection
#
# 3.  `embed_one.py` must be import‑able from the current directory.
#
# Usage
# ─────
#   python3 test.py
#
###############################################################################

import os
import json
from embed_one import lambda_handler

# ─── Configurable test set ──────────────────────────────────────────
# List a couple of platform+code pairs that you KNOW already have
#   • frames/0.jpg … in S3
#   • is_extracted = true, is_embedded = false   in Supabase
TEST_VIDEOS = [
    ("instagram", "ABcd1234"),
    ("instagram", "Efgh5678"),
]

def build_event(pairs):
    """Emulate the SQS event structure used in production."""
    return {
        "Records": [
            {"body": json.dumps({"platform": p, "code": c})}
            for p, c in pairs
        ]
    }

def test_bulk():
    print("» BULK test on", len(TEST_VIDEOS), "videos")
    event = build_event(TEST_VIDEOS)
    result = lambda_handler(event, None)
    print(json.dumps(result, indent=2))

def test_single():
    print("» SINGLE video test")
    event = build_event([TEST_VIDEOS[0]])
    result = lambda_handler(event, None)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    # Force DEBUG logging inside the Lambda (if you wired that env var)
    os.environ.setdefault("LOG_LEVEL", "DEBUG")

    test_bulk()
    print("\n" + "=" * 70 + "\n")
    test_single()
