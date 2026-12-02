- Fixed: adding a large selection to a picture set, or replacing a set's
  members, read every picture on its own while holding the library's single
  writer, so a 10,000-picture add stalled other edits. The pictures are now
  checked in one read.
