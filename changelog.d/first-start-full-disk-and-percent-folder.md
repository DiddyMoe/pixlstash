- Fixed: a Docker container that ran out of disk space on its first start could
  not start again, even with space free. An empty settings file was left behind.
  The next start now writes the settings again.
