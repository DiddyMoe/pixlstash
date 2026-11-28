- Fixed: a picture imported while faces were being detected again on a
  picture just deleted forever could lose its faces, one named after a
  person included, and take the deleted picture's. Detections are now
  saved only to the picture they were found in.
