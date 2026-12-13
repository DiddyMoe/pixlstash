- Fixed: a caption file that another tool saved in an older text encoding (for
  example Windows-1252) was not updated when the picture's tags or description
  changed, and its accented characters were read in as `�`. PixlStash now reads
  them as they were written, and saves the file back in UTF-8 with the same
  text. A Windows-1252 caption the library already holds with `�` is read again
  at the next folder scan (its tags only in a folder that syncs tags), unless it
  was edited in PixlStash since.
