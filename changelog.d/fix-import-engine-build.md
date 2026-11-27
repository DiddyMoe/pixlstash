- Fixed: in a library opened without its AI models (the models failed to
  load when switching to it), an import that brought new pictures waited on
  another load attempt and failed when that load failed; the import now
  finishes first and the load runs afterwards.
