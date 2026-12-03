- Fixed: changing a person's name or description read each of their pictures
  from the database one at a time, holding up imports and other edits for
  seconds on a person who appears in thousands of pictures. Their pictures are
  now read together in one query.
