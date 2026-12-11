- Fixed: with a very large drive unplugged, once more than 100,000 pictures
  were held back, a background step skipped the rest of that drive's pictures
  without holding them, so it picked them again on every pass. Every picture
  on an unplugged drive now waits for its drive to return.
