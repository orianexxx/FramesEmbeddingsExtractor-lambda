#!/usr/bin/env python
"""
Serverless-compatible re-index via search_after on _id, with throttling/backoff on 429.
"""

import argparse
import sys
import time
import boto3
from opensearchpy import OpenSearch, helpers, RequestsHttpConnection
from opensearchpy.helpers.errors import BulkIndexError
from opensearchpy.exceptions import TransportError
from requests_aws4auth import AWS4Auth

def make_client(endpoint: str, region: str) -> OpenSearch:
    sess, creds = boto3.Session(), boto3.Session().get_credentials()
    auth = AWS4Auth(
        creds.access_key, creds.secret_key,
        region, "aoss", session_token=creds.token
    )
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
    """
    Yields lists of hits, paging via search_after on _id until fewer than batch docs.
    """
    query = {
        "query": {"match_all": {}},
        "sort":  [{"_id": "asc"}]
    }

    while True:
        resp = client.search(index=index, size=batch, body=query)
        hits = resp["hits"]["hits"]
        if not hits:
            return
        yield hits
        if len(hits) < batch:
            return
        # prepare for next page
        last_sort = hits[-1]["sort"]
        query["search_after"] = last_sort

def main():
    p = argparse.ArgumentParser(description="Re-index AOSS indices with retry/backoff")
    p.add_argument("--endpoint", required=True, help="AOSS collection endpoint")
    p.add_argument("--region",   default="us-east-1", help="AWS region")
    p.add_argument("--src",      required=True, help="Source index name")
    p.add_argument("--dest",     required=True, help="Destination index name")
    p.add_argument("--batch",    type=int, default=5000, help="Page size (docs per scroll)")
    args = p.parse_args()

    client = make_client(args.endpoint, args.region)

    # sanity check indices exist
    for idx in (args.src, args.dest):
        if not client.indices.exists(idx):
            sys.exit(f"❌  Index '{idx}' not found.")

    total, start = 0, time.time()

    for hits in page_search(client, args.src, args.batch):
        # prepare bulk actions (omit _id so AOSS assigns one)
        actions = ({
            "_op_type": "index",
            "_index":   args.dest,
            "_source":  h["_source"],
        } for h in hits)

        # retryable bulk with backoff on 429
        max_retries = 5
        backoff     = 1.0
        for attempt in range(1, max_retries + 1):
            try:
                helpers.bulk(client, actions, refresh=False)
                break
            except BulkIndexError as e:
                # non-429 errors inside the bulk payload
                print(f"\n⚠️  Warning: {len(e.errors)} docs failed to index, continuing…",
                      file=sys.stderr)
                break
            except TransportError as e:
                if e.status_code == 429 and attempt < max_retries:
                    print(f"\n⏳  Throttled (429), retry {attempt}/{max_retries} after {backoff:.1f}s…",
                          file=sys.stderr)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
                else:
                    print(f"\n❌  Bulk failed with {e.status_code}: {e.error}, skipping batch",
                          file=sys.stderr)
                    break

        total += len(hits)
        rate = total / max(1e-3, (time.time() - start))
        print(f"\r{total:,} docs copied · {rate:,.0f} docs/s", end="", flush=True)

    client.indices.refresh(args.dest)
    print(f"\n✅  Completed: {total:,} docs from '{args.src}' → '{args.dest}'")

if __name__ == "__main__":
    main()
