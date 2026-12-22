#!/bin/bash
# Static copy of the site for Vercel (the live demo needs server.py on the Mac; the page says so when it is missing).
#   bash site/build_static.sh && (cd site/_deploy && vercel deploy --prod --yes)
set -e
cd "$(dirname "$0")/.."
OUT=site/_deploy
rm -rf "$OUT/img" "$OUT"/*.html "$OUT"/*.js "$OUT"/*.pdf "$OUT"/*.png 2>/dev/null || true
mkdir -p "$OUT/img"
.venv/bin/python site/make_compare_data.py > /dev/null
cp site/index.html site/map.html site/compare.html site/compare_data.js site/explorer.js "$OUT/"
[ -f site/viz_data.json ] && cp site/viz_data.json "$OUT/"
cp paper/paper.pdf "$OUT/paper.pdf"
[ -f proto/results/gallery.png ] && cp proto/results/gallery.png "$OUT/gallery.png"
for f in clusterability/results/prior2_samples.png router/results/router_map.png router/results/router_map_hard.png \
         paper/figs/switch_examples.png paper/figs/universal_training.png zoom/results/zoom_examples.png; do
  [ -f "$f" ] && cp "$f" "$OUT/img/" || echo "missing (also missing locally): $f"
done
cat > "$OUT/vercel.json" <<'J'
{ "cleanUrls": false, "headers": [{ "source": "/(.*)", "headers": [{ "key": "Cache-Control", "value": "public, max-age=300" }] }] }
J
du -sh "$OUT"; ls "$OUT" "$OUT/img"
