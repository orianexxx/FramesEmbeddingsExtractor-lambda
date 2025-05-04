#!/usr/bin/env python3
"""
del_os_documents.py  –  Delete *all* documents from the specified
OpenSearch Serverless indices, leaving mappings/settings intact.

❗  Requires:
      • boto3
      • requests
      • requests‑aws4auth   (pip install requests-aws4auth)
"""

import sys
import json
import boto3
import requests
from requests_aws4auth import AWS4Auth

# ── 1. CONFIG  ──────────────────────────────────────────────────────────────────
REGION      = "us-east-1"
ENDPOINT    = "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com"
INDICES     = ["videos", "video_frames"]
TIMEOUT_SEC = 60

# ── 2. CONFIRMATION  ────────────────────────────────────────────────────────────
print("*** DANGER ***")
print("This will DELETE *every* document (but not the index itself) in:")
print("   " + ", ".join(INDICES))
resp = input("Type 'y' to proceed → ").strip().lower()
if resp != "y":
    print("Aborted.")
    sys.exit(0)

# ── 3. AUTH  ────────────────────────────────────────────────────────────────────
session     = boto3.Session()                 # picks up env vars / profile / role
creds       = session.get_credentials()
awsauth     = AWS4Auth(
    creds.access_key,
    creds.secret_key,
    REGION,
    "aoss",
    session_token=creds.token,
)

# ── 4. DELETE‑BY‑QUERY helper  ─────────────────────────────────────────────────
QUERY = {"query": {"match_all": {}}}
headers = {"Content-Type": "application/json"}

def purge(index: str) -> None:
    path = f"{ENDPOINT}/{index}/_delete_by_query"
    params = {"conflicts": "proceed", "wait_for_completion": "true"}
    r = requests.post(path, auth=awsauth, headers=headers,
                      params=params, json=QUERY, timeout=TIMEOUT_SEC)

    if not r.ok:
        raise RuntimeError(f"{r.status_code} {r.text}")

    body = r.json()
    deleted = body.get("deleted", 0)
    print(f"✓ {index:<15} → removed {deleted} docs")

# ── 5. RUN  ────────────────────────────────────────────────────────────────────
for idx in INDICES:
    try:
        purge(idx)
    except Exception as exc:
        print(f"✗ ERROR purging {idx}: {exc}")
