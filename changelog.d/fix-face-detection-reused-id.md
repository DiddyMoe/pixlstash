- Fixed: a picture imported while face detection was still working on a
  picture just deleted forever could take that picture's faces and thumbnail
  crop, and then was never checked for faces of its own. Detections are now
  saved only to the picture they were found in.
