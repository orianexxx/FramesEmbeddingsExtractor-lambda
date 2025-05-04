import boto3
import requests
from requests_aws4auth import AWS4Auth

region = 'us-east-1'
service = 'aoss'

# AWS credentials (uses whatever profile or instance role you're running under)
credentials = boto3.Session().get_credentials()
awsauth = AWS4Auth(
    credentials.access_key,
    credentials.secret_key,
    region,
    service,
    session_token=credentials.token
)

host = 'https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com'
indices = ['videos', 'video_frames']

query = {
    "query": {
        "match_all": {}
    },
    "size": 10   # Optional: limit to 10 documents per index
}

for index in indices:
    url = f"{host}/{index}/_search"
    response = requests.get(url, auth=awsauth, json=query)
    print(f"\nResults for index: {index}")
    if response.ok:
        data = response.json()
        hits = data.get('hits', {}).get('hits', [])
        print(f"Found {len(hits)} documents.")
        if hits:
            for doc in hits:
                print(doc['_source'])
        else:
            print("No documents found in this index.")
    else:
        print(f"Error: {response.status_code} - {response.text}")

