- Fixed: reading the text in a picture, and finding objects in it with
  Segment, opened every JPEG at full size before shrinking it to the 1,024
  pixels Florence-2 reads. They now decode a reduced copy directly, and the
  boxes still land on the full-size picture.
