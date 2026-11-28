- Fixed: with more pictures selected than SQLite binds in one statement (for
  example after Ctrl+A on a large library), the set and project menus kept
  every entry disabled and the person menu showed no checkmarks, because
  reading the selection's membership failed.
