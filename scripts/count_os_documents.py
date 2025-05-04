#!/usr/bin/env python3
import boto3, requests, json
from requests_aws4auth import AWS4Auth

REGION   = "us-east-1"
SERVICE  = "aoss"
HOST     = "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com"
INDICES  = ["videos", "video_frames"]      # add more as needed

creds  = boto3.Session().get_credentials()
auth   = AWS4Auth(creds.access_key, creds.secret_key,
                  REGION, SERVICE, session_token=creds.token)

for idx in INDICES:
    url  = f"{HOST}/{idx}/_count"
    resp = requests.get(url, auth=auth, json={"query":{"match_all":{}}})
    if resp.ok:
        print(f"{idx:<15} → {resp.json()['count']:>8,} docs")
    else:
        print(f"{idx:<15} → error {resp.status_code}: {resp.text}")
