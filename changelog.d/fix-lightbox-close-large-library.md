- Fixed: on a large library, closing the lightbox could take a second or more,
  because the hidden filmstrip re-indexed every loaded picture as it closed.
  It now waits until the lightbox opens again.
