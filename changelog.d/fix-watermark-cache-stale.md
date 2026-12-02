- Fixed: after the owner replaced their watermark, a READ token with the
  watermark still got pictures it had already seen carrying the old one.
  The stored watermarked copy is now named for the watermark it carries, so
  the next request is drawn with the current watermark.
