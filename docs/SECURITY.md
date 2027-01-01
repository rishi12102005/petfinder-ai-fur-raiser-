# Security checks, December 26, 2026

The site is static files with no server, accounts or payments. A review on localhost found no script injection and no high-severity problem. It cannot show that no attack is possible.

**Fixed after the review:** a bad shared link could lead to the saved draft being overwritten; costs from a link could become the visitor's own; the photo size check could be passed with a padded JPEG; the care card widget kept old content and accepted links the app rejects; the contact-detail filter missed some number and web address forms; a broken saved draft stopped the page; many quick breed changes queued many 3D builds. `app/_headers` now stops other sites framing the app, while the widget can still be framed.

The draft, link-cost, widget and filter cases have checks in `tests/`. The headers file was tried on a local server that applies it: the app cannot be framed and the widget can.

**Tested and passed:** malformed, oversized and `__proto__` link data; signature changes; CSV formula prefixes; extreme form values; 500 view and breed changes with no steady memory or WebGL growth. No published advisory was found for onnxruntime 1.31.1.

**Not tested:** the headers on the live host (Cloudflare applies `_headers`; `http.server` does not), other browsers, phones, repeated photo checks, and the vendored model files against upstream hashes. Contact-detail filtering is best effort.
