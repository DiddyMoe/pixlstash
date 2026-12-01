- Fixed: exporting with object boxes (COCO or Ideogram JSON) measured a photo
  stored on its side (most phone portraits) by its sideways size, so the
  COCO file gave its width and height the wrong way round and the Ideogram
  boxes were stretched. Both now use the picture's size as it is shown.
