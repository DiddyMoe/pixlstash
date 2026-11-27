- Fixed: a device reaching PixlStash from the internet through an IPv6 tunnel
  or translator (6to4, Teredo, local NAT64) counted as on your local network,
  so the limits on remote devices, such as full access and HTTPS, did not
  apply to it.
