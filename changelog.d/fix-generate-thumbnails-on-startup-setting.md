- Removed: the `generate_thumbnails_on_startup` setting in `server-config.json`
  had no effect; missing thumbnails are always made in the background after
  start-up. A config file that still has the key starts as before.
