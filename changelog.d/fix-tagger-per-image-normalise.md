- Fixed: tagging prepared each picture's pixels for the model one at a time on
  the processor, keeping the server busy while imports and browsing waited.
  Each batch is now prepared in one step, on the graphics card when there is
  one.
