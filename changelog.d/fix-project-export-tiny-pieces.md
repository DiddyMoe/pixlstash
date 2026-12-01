- Fixed: downloading a project as a ZIP crawled at under 1 MB/s, about six
  minutes for a 270 MB project, because the server sent the archive a few
  hundred bytes at a time. It is now sent in large pieces.
