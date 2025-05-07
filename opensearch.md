PUT videos
{
  "settings": {
    "index": {
      "knn": true
    }
  },
  "mappings": {
    "properties": {
      "vector": {
        "type": "knn_vector",
        "dimension": 1024,
        "method": {
          "name": "hnsw",
          "engine": "nmslib",
          "space_type": "cosinesimil",
          "parameters": {
            "m": 16,
            "ef_construction": 512
          }
        }
      },
      "code": {
        "type": "keyword",
        "fields": {
          "text": { "type": "text", "analyzer": "english" }
        }
      },
      "platform": {
        "type": "keyword",
        "fields": {
          "text": { "type": "text", "analyzer": "english" }
        }
      },
      "frames":  { "type": "integer" },
      "video_id":{ "type": "text",    "analyzer": "english" }
    }
  }
}

PUT video_frames
{
  "settings": {
    "index": {
      "knn": true
    }
  },
  "mappings": {
    "properties": {
      "vector": {
        "type": "knn_vector",
        "dimension": 1024,
        "method": {
          "name": "hnsw",
          "engine": "nmslib",
          "space_type": "cosinesimil",
          "parameters": {
            "m": 16,
            "ef_construction": 512
          }
        }
      },
      "code": {
        "type": "keyword",
        "fields": {
          "text": { "type": "text", "analyzer": "english" }
        }
      },
      "platform": {
        "type": "keyword",
        "fields": {
          "text": { "type": "text", "analyzer": "english" }
        }
      },
      "frame":    { "type": "integer" },
      "video_id": { "type": "text",    "analyzer": "english" }
    }
  }
}

awscurl --service aoss \
  -XPUT "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com/video_frames" \
  -d @video_frames.json

awscurl --service aoss \
  -XPUT "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com/videos" \
  -d @videos.json
