- Fixed: Florence-2 and JoyCaption opened every JPEG at full size before
  shrinking it to the 512 or 640 pixels the model reads, which slowed
  captioning. They now decode a reduced copy directly.
