- Fixed: stopping the server while more than one background task would not
  end waited a minute for each in turn, past Docker's 80 s grace period, so
  the container was killed before its last database writes.
