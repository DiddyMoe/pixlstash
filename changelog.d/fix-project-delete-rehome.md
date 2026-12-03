- Fixed: deleting a project looked up the next project of each of its
  pictures one at a time and loaded every picture in full, holding up imports
  and other edits for seconds on a project of thousands. The pictures are now
  re-homed from one query.
