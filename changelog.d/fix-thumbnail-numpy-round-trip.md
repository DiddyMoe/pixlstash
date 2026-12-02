- Fixed: making a thumbnail copied the decoded picture into a pixel array and
  back before shrinking it, which held up other work while it ran. Thumbnails
  now go straight from the decoder to the resize, roughly doubling how many a
  busy import builds per second.
