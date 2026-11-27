- Fixed: the one-shot import (the ComfyUI node's route) no longer reads every
  file it is sent into memory before importing; each file, alone or inside a
  zip, is copied to disk piece by piece, so a large batch no longer needs as
  much free memory as it has bytes.
