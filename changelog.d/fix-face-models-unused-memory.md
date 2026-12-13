- Fixed: face recognition kept three models it never uses (face landmarks,
  gender and age; about 150 MB with the default model pack) in GPU memory or
  RAM. Only the face finder and the face matcher stay in memory now.
