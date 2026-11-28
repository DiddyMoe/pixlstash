- Fixed: drawing a face on a picture while face detection was still working
  on it threw away the faces found in every picture of that batch, which
  then had to be detected again. The drawn face is kept and the rest of the
  batch is saved.
