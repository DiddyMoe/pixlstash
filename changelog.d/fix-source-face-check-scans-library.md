- Fixed: the background check for generated pictures awaiting a face match
  with their source picture read the whole library on every pass, even when
  there was nothing to match. It now looks only at generated pictures.
