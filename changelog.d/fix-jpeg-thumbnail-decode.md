- Fixed: making a thumbnail for a JPEG decoded the whole picture at full size,
  which made imports and folder scans of camera photos several times slower
  than needed. It now decodes the JPEG at the smallest scale the thumbnail
  needs.
