- The API's tag scan (`POST /tag_suggestions/scan`) runs in the background and
  answers at once with its job, so a scan of a large library no longer holds a
  request open for minutes. Its suspects appear in `GET /tag_suggestions` when
  it ends.
