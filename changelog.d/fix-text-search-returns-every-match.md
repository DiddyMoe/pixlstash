- Fixed: a text search returned every picture that matched, however many, so a
  common word in a large library made a long wait and a very large download.
  It now returns the best 10,000 matches, as the grid always meant to show, and
  an export of a search packages the same pictures.
