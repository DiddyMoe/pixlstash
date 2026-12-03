- Fixed: when the face model changed, or on "Detect faces again", a picture
  whose file could not be read at that moment (no permission, a disk or network
  error) lost its detected faces, and after a model change the people assigned
  to them. Its faces are now kept and refreshed once the file reads again.
