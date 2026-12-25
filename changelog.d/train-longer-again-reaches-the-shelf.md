- Fixed: a LoRA trained longer more than once from an earlier step did not reach
  the shelf. It does now, also after a try that stopped early. Every older file
  stays on the shelf, named for the take it came from.
