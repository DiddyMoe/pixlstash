- Fixed: the check for new pictures in watch folders waited for any save in
  progress to finish before it could read the folder list, holding up the
  other background checks behind it. It now reads the list straight away.
