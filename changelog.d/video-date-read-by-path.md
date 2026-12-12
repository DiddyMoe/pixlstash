- Fixed: indexing a reference folder, or importing a folder in place, read
  each video whole into memory just to find its recording date, so a large
  clip could stall the scan or run the server out of memory. The date is now
  read from the video's header alone.
