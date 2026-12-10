- Fixed: on the first run, while the JoyCaption captioning model was
  downloading, every other model PixlStash loads (the tagger, Florence-2, the
  models behind picture embeddings and text search) waited for the download to
  finish. They now load while it downloads.
