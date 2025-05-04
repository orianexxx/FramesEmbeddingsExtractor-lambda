PUT /video_frames
{
  "settings": { "index": { "knn": true } },
  "mappings": {
    "properties": {
      "vector":   { "type": "knn_vector", "dimension": 1024,
                    "method": { "name": "hnsw", "engine": "nmslib", "space_type": "cosinesimil" } },
      "platform": { "type": "keyword" },
      "code":     { "type": "keyword" },
      "frame":    { "type": "integer" }
    }
  }
}

PUT /videos
{
  "settings": { "index": { "knn": true } },
  "mappings": {
    "properties": {
      "vector":   { "type": "knn_vector", "dimension": 1024 },
      "platform": { "type": "keyword" },
      "code":     { "type": "keyword" },
      "frames":   { "type": "integer" }
    }
  }
}

awscurl --service aoss \
  -XPUT "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com/video_frames" \
  -d @video_frames.json

awscurl --service aoss \
  -XPUT "https://18p2k29qbg74ionhxff7.us-east-1.aoss.amazonaws.com/videos" \
  -d @videos.json
