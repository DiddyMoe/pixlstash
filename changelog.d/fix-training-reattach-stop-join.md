- Fixed: a training run that PixlStash picked up again after a restart, and
  that finished just as the library was switched or PixlStash closed, could be
  marked failed although its LoRA had been saved. Switching or closing now
  waits for that run to be imported.
