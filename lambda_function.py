import os, json, base64, logging, pathlib, boto3, numpy as np
from typing import Dict, Any, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from supabase import create_client
from opensearchpy import OpenSearch, RequestsHttpConnection

# ╔══════════════════════════════════════════════════════════════════╗
# ║  1.  CONFIGURATION                                               ║
# ╚══════════════════════════════════════════════════════════════════╝
S3_BUCKET_FRAMES   = os.getenv("S3_BUCKET_FRAMES", "oriane-contents")
MODEL_ID           = os.getenv("MODEL_ID", "amazon.titan-embed-multimodal-v1")
BEDROCK_REGION     = os.getenv("BEDROCK_REGION", "us-east-1")
EMB_DIM            = int(os.getenv("EMB_DIM", "1024"))
MAX_BATCH          = int(os.getenv("MAX_FRAMES_PER_BATCH", "20"))
CONCURRENCY_LIMIT  = int(os.getenv("CONCURRENCY_LIMIT", "4"))

SUPABASE_URL       = os.getenv("SUPABASE_URL")
SUPABASE_KEY       = os.getenv("SUPABASE_KEY")

OS_ENDPOINT        = os.getenv("OS_ENDPOINT")           # host only
OS_PASS            = os.getenv("OS_PASS", "")           # blank → IAM only

LOG_LEVEL          = os.getenv("LOG_LEVEL", "INFO").upper()

# ╔══════════════════════════════════════════════════════════════════╗
# ║  2.  CLIENTS & LOGGING                                           ║
# ╚══════════════════════════════════════════════════════════════════╝
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s %(levelname)s [%(code)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
root_log = logging.getLogger()

def get_log(code: str = "-") -> logging.LoggerAdapter:
    return logging.LoggerAdapter(root_log, {"code": code})

s3        = boto3.client("s3")
bedrock   = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
supabase  = create_client(SUPABASE_URL, SUPABASE_KEY)
os_client = OpenSearch(
    hosts=[{"host": OS_ENDPOINT, "port": 443}],
    http_auth=("os-user", OS_PASS) if OS_PASS else None,
    use_ssl=True,
    connection_class=RequestsHttpConnection,
    timeout=40,
)

# ╔══════════════════════════════════════════════════════════════════╗
# ║  3.  SUPABASE HELPERS                                           ║
# ╚══════════════════════════════════════════════════════════════════╝
def mark_video(code: str, **fields) -> None:
    supabase.table("insta_content").update(fields).eq("code", code).execute()

def log_frame_error(code: str, frame: int, msg: str) -> None:
    supabase.table("embedding_errors").insert(
        {"code": code, "frame": frame, "error": msg}
    ).execute()

# ╔══════════════════════════════════════════════════════════════════╗
# ║  4.  S3 & BEDROCK HELPERS                                        ║
# ╚══════════════════════════════════════════════════════════════════╝
def list_frame_keys(platform: str, code: str):
    prefix = f"{platform}/{code}/frames/"
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=S3_BUCKET_FRAMES, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".jpg"):
                yield obj["Key"]

def b64_s3_object(key: str) -> str:
    data = s3.get_object(Bucket=S3_BUCKET_FRAMES, Key=key)["Body"].read()
    return base64.b64encode(data).decode()

def titan_embed(b64_imgs: List[str]) -> List[List[float]]:
    body = json.dumps(
        [
            {
                "inputImage": b64,
                "embeddingConfig": {"outputEmbeddingLength": EMB_DIM},
            }
            for b64 in b64_imgs
        ]
    )
    rsp = bedrock.invoke_model(
        modelId=MODEL_ID,
        accept="application/json",
        contentType="application/json",
        body=body,
    )
    return [x["embedding"] for x in json.loads(rsp["body"].read())]

# ╔══════════════════════════════════════════════════════════════════╗
# ║  5.  OPENSEARCH BULK HELPERS                                     ║
# ╚══════════════════════════════════════════════════════════════════╝
def bulk_gen(index: str, docs: List[Dict[str, Any]]):
    for d in docs:
        yield {"index": {"_index": index, "_id": d.pop("_id", None)}}
        yield d

def index_frames(frame_docs: List[Dict[str, Any]]) -> None:
    os_client.bulk(bulk_gen("video_frames", frame_docs))

def index_video(video_id: str, vec: List[float], platform: str, code: str, n: int):
    os_client.index(
        index="videos",
        id=video_id,
        body={
            "vector": vec,
            "platform": platform,
            "code": code,
            "frames": n,
        },
    )

# ╔══════════════════════════════════════════════════════════════════╗
# ║  6.  CORE PROCESS PER VIDEO                                      ║
# ╚══════════════════════════════════════════════════════════════════╝
def embed_video(platform: str, code: str, log) -> None:
    keys = list(list_frame_keys(platform, code))
    if not keys:
        raise RuntimeError("no frames found")

    frame_docs, vecs = [], []
    for i in range(0, len(keys), MAX_BATCH):
        chunk = keys[i : i + MAX_BATCH]
        try:
            embeds = titan_embed([b64_s3_object(k) for k in chunk])
        except Exception as e:
            for k in chunk:
                frame_num = int(pathlib.Path(k).stem)
                log_frame_error(code, frame_num, str(e))
            raise

        for k, v in zip(chunk, embeds):
            frame_num = int(pathlib.Path(k).stem)
            doc_id = f"{platform}|{code}|{frame_num}"
            frame_docs.append(
                {
                    "_id": doc_id,
                    "vector": v,
                    "platform": platform,
                    "code": code,
                    "frame": frame_num,
                }
            )
            vecs.append(v)

    index_frames(frame_docs)
    pooled = np.mean(vecs, axis=0).tolist()
    video_id = f"{platform}|{code}"
    index_video(video_id, pooled, platform, code, len(vecs))
    mark_video(code, is_embedded=True)
    log.info(f"✓ indexed {len(vecs)} frames")

# ╔══════════════════════════════════════════════════════════════════╗
# ║  7.  PER‑RECORD WRAPPER (handles Supabase + error flags)         ║
# ╚══════════════════════════════════════════════════════════════════╝
def process_record(record: Dict[str, Any]) -> Dict[str, Any]:
    body = json.loads(record.get("body", "{}"))
    platform, code = body["platform"], body["code"]
    log = get_log(code)
    log.info("⏩ start")

    try:
        embed_video(platform, code, log)
        return {"code": code, "status": "done"}
    except Exception as e:
        log.error(f"✗ {e}")
        mark_video(code, is_embedded=False, embed_error=str(e))
        raise

# ╔══════════════════════════════════════════════════════════════════╗
# ║  8.  LAMBDA HANDLER (thread‑pool parallelism)                    ║
# ╚══════════════════════════════════════════════════════════════════╝
def lambda_handler(event, _ctx):
    records = event.get("Records", [])
    results = []
    with ThreadPoolExecutor(max_workers=CONCURRENCY_LIMIT) as pool:
        futs = [pool.submit(process_record, r) for r in records]
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception:
                # let the exception propagate to keep SQS retry semantics
                raise
    return {"status": "completed", "results": results}
