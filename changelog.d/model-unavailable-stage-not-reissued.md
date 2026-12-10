- Fixed: when the CLIP model could not be loaded, the background pass that
  makes picture embeddings took the same pictures again on every round and
  tried to load the model each time. It now pauses and tries again ten minutes
  later.
