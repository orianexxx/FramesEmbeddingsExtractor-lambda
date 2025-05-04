#!/usr/bin/env python3
"""
Count documents in every OpenSearch index (Serverless‑safe).
"""

import boto3, requests, sys
from requests_aws4auth import AWS4Auth

HOST    = "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com"
REGION  = "us-east-1"
SERVICE = "aoss"          # signing name for OpenSearch Serverless

creds = boto3.Session().get_credentials()
auth  = AWS4Auth(creds.access_key, creds.secret_key,
                 REGION, SERVICE, session_token=creds.token)

def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr); sys.exit(1)

try:
    cat = requests.get(f"{HOST}/_cat/indices?format=json", auth=auth, timeout=10)
    cat.raise_for_status()
except Exception as e:
    die(f"cannot list indices – {e}")

indices_meta = cat.json()
if not indices_meta:
    print("No indices found."); sys.exit(0)

print(f"Found {len(indices_meta)} indices:\n")

for meta in sorted(indices_meta, key=lambda m: m['index']):
    idx = meta['index']
    try:
        cnt = requests.get(f"{HOST}/{idx}/_count", auth=auth, timeout=10).json()["count"]
    except Exception as e:
        cnt = "?"
        print(f"  (failed to count {idx}: {e})")
    print(f"{idx:<15} → {cnt:>6} docs")
