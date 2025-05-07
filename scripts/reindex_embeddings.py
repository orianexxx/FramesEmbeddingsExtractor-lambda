#!/usr/bin/env python
"""
Serverless-compatible re-index via search_after on _id.
"""

import argparse
import sys
import time
import boto3
from opensearchpy import OpenSearch, helpers, RequestsHttpConnection
from opensearchpy.helpers.errors import BulkIndexError
from requests_aws4auth import AWS4Auth

def make_client(endpoint: str, region: str) -> OpenSearch:
    sess, creds = boto3.Session(), boto3.Session().get_credentials()
    auth = AWS4Auth(creds.access_key, creds.secret_key,
                    region, "aoss", session_token=creds.token)
    host = endpoint.replace("https://", "").strip("/")
    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=60,
        max_retries=3,
        retry_on_timeout=True,
    )

def page_search(client: OpenSearch, index: str, batch: int):
    sort_clause = [{ "_id": "asc" }]
    # initial page in the body
    body = {
        "query": { "match_all": {} },
        "sort":  sort_clause
    }
    resp = client.search(index=index, size=batch, body=body)
    hits = resp["hits"]["hits"]
    if not hits:
        return
    yield hits

    # subsequent pages via search_after in the body
    while len(hits) == batch:
        last_sort = hits[-1]["sort"]
        body["search_after"] = last_sort
        resp = client.search(index=index, size=batch, body=body)
        hits = resp["hits"]["hits"]
        if not hits:
            break
        yield hits

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--region",   default="us-east-1")
    p.add_argument("--src",      required=True)
    p.add_argument("--dest",     required=True)
    p.add_argument("--batch",    type=int, default=5000)
    args = p.parse_args()

    client = make_client(args.endpoint, args.region)

    # sanity check
    for idx in (args.src, args.dest):
        if not client.indices.exists(idx):
            sys.exit(f"❌  Index '{idx}' not found.")

    total, start = 0, time.time()
    for hits in page_search(client, args.src, args.batch):
        actions = ({
            "_op_type": "index",
            "_index":   args.dest,
            # drop "_id" so Serverless assigns one
            "_source":  h["_source"],
        } for h in hits)

        try:
            helpers.bulk(client, actions, refresh=False)
        except BulkIndexError as e:
            print(f"\n⚠️  Warning: {len(e.errors)} docs failed to index, continuing…",
                  file=sys.stderr)

        total += len(hits)
        rate = total / max(1e-3, (time.time() - start))
        print(f"\r{total:,} docs copied · {rate:,.0f} docs/s",
              end="", flush=True)

    client.indices.refresh(args.dest)
    print(f"\n✅ Completed: {total:,} docs from '{args.src}' → '{args.dest}'")

if __name__ == "__main__":
    main()
