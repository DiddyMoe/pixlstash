- The import dialog can take a folder: every picture in it and in all of its
  subfolders is imported, and dragging several folders in at once works too.
  A notice says how many of the files were skipped as unsupported, instead of
  leaving them out without a word.
- Fixed: importing many large pictures at once (30 or more, a few hundred MB in
  all) could fail partway on a slow connection, or while an earlier batch was
  still waiting its turn, and a failed batch threw away the files already
  sent. Big imports now finish, and a drop too large for the library's disk is
  refused before anything is uploaded, saying how much room it needs.
- Fixed: the stats sidebar could show "failed to load", or an older view's
  numbers, after a newer read had already loaded. It has a refresh button now,
  and its tag statistics load faster on large libraries.
- Fixed: while one tab imported, other open tabs could freeze or miss the new
  pictures, and a picture imported during a search could appear among the
  results it did not match.
- Fixed: one file change PixlStash could not process ended the watch on that
  folder until restart; the watch now carries on and logs the failure.
- Fixed: Ctrl+C could wait for a long library read to finish before quitting,
  and the log file stopped recording once the server had started.
- Fixed: signing out, changing the password, or deleting, revoking or outliving
  a token left the live updates opened with it running in other tabs; they now
  stop.
