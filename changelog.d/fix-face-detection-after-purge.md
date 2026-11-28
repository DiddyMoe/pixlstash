- Fixed: deleting a picture forever from the Scrapheap while face detection
  was still working on it threw away the faces found in every other picture
  of that batch, which then had to be detected again. The rest of the batch
  is now saved.
