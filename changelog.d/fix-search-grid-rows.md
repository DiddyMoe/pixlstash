- Fixed: a text search sent the grid every picture's full details, about three
  and a half times what the grid uses; it now sends only what the grid shows,
  so a search with thousands of results downloads faster. In the API,
  `GET /pictures/search` honours `fields=grid` as `GET /pictures` does.
