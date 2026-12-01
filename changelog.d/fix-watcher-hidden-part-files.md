- Fixed: while pictures were imported into a library folder, each picture's
  temporary file woke the library's folder check again, though that check
  skips such files. Temporary files no longer wake it.
