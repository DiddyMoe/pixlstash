- Fixed: in the desktop app, a start that took longer than two minutes, such
  as the first start after an update while the library is upgraded, was
  reported as "GPU acceleration unavailable" and switched GPU acceleration off.
  It now says that PixlStash was still starting, leaves GPU acceleration on,
  and gives the path of the server log.
