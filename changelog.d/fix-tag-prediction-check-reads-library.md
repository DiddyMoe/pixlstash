- Fixed: on a large library with nothing left to do, the background check for
  pictures still missing tag predictions read every picture's full row each
  time it ran, and the matching count in the Tasks panel looked up every
  picture's tags. Both now rule out the pictures that already have
  predictions first, from the index alone.
