- Fixed: with a GPU memory limit set, captioning could start a batch of
  pictures that did not fit, run out of GPU memory and fall back to the much
  slower CPU. Florence-2 now reserves the memory a batch actually uses.
