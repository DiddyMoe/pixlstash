- Edits, tags and imports wait less while a snapshot is taken. They now wait
  only while the library's database is copied, not while the copy is cleaned
  and compressed, which on a large library is more than half the time.
