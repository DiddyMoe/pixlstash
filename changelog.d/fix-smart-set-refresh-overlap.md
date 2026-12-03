- Fixed: while a long background pass such as tagging ran, smart sets could
  refresh several times at once, each copy listing the whole library again
  and waiting on the database writer. One refresh now runs at a time, and a
  change made during it is picked up by one more refresh after it.
