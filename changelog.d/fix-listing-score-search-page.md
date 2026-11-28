- Fixed: a picture listing, count or stream given a `min_score` or `max_score`
  such as `1.0`, or a search given such an `offset` or `limit`, failed with a
  server error; it is now refused as invalid.
