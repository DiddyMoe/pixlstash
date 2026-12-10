- Fixed: Florence-2 and JoyCaption decoded every JPEG at full size before
  shrinking it to the 512 or 640 pixels they read, which slowed captioning.
  They now decode a reduced copy directly.
