- Fixed: reading a PNG's EXIF decoded the whole picture first, which added
  about a third to each PNG's import and slowed the metadata panel, the
  orientation backfill and plugin runs. A PNG is now decoded for its EXIF only
  when metadata follows its pixels.
