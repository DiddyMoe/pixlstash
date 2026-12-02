- Fixed: `docker compose down` or a restart killed PixlStash 10 seconds
  after asking it to stop, cutting off a task that was still finishing and
  the last database writes. The container now gets 80 seconds to shut down.
