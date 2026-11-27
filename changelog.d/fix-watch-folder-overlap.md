- Fixed: a watch folder that overlaps a library's folder, a reference folder or
  another watch folder (saved before such folders were refused) is no longer
  scanned, so Delete after import cannot remove files that belong to them; the
  log says which folder and why.
