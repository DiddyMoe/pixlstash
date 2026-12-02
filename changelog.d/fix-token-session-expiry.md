- Fixed: signing in with an API token that has an expiry date gave a session
  that kept working after the token expired; the session and its live-update
  connection now end when the token does.
