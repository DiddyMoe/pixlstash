- Fixed: adding or removing a tag on a large selection sent one request per
  picture and tag, so tagging thousands of pictures was slow. It now sends one
  request per 1,000 pictures, and one Undo still reverses the whole change.
