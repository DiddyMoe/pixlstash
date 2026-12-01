- Fixed: every five minutes the library rescan read every picture it had
  already indexed through the queue that saves changes, so on a large library
  a rating, a tag or an import could stall for up to about ten seconds at
  random. The rescan now reads without holding up changes.
