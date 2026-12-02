- Fixed: on a large library, the grid loaded pages slowly for several seconds
  every five minutes while the library rescan ran. Unless caption files are
  synced for the library, a rescan that finds no picture moved or deleted now
  reads only where each picture is, and takes a fraction of the time.
