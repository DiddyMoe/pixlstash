- Fixed: when the GPU ran out of memory while making picture embeddings,
  text embeddings or tags, that model moved to the CPU and was loaded there
  again every time until PixlStash restarted. It now goes back to the GPU the
  next time it is loaded after being released: when "Keep models in memory
  and VRAM" is off, or when PixlStash makes room on the GPU for another
  program.
