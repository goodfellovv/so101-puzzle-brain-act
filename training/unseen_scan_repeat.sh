#!/bin/bash
# Recover U334 and U343 using the public pictures only, in a new directory.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
art=experiments/unseen/cards
src=checkpoints/unseen
base=outputs/unseen/u347
dst=${1:-outputs/unseen/u349}
mkdir -p "$dst"
package="$src/u297-package.pt"
kitchen=(data/unseen/kitchen.zip "$art/kitchen.json")
islands=(data/unseen/islands.zip "$art/islands.json")
python scan_box.py --kit "${kitchen[@]}" --shots "$base/00" --package "$package" --output "$dst/kitchen.json"
python scan_box.py --kit "${islands[@]}" --shots "$base/01" --package "$package" --output "$dst/islands.json"
python sticker_registration.py --kit "${kitchen[@]}" --package "$package" \
    --layout "$dst/kitchen.json" --output "$dst/u334.pt"
python layout_catalogue.py --existing "$src/u318.pt" --package "$package" \
    --kit "${kitchen[@]}" "$dst/kitchen.json" --kit "${islands[@]}" "$dst/islands.json" \
    --output "$dst/u343.pt"
# No truth is read until all outputs have been generated.
cmp "$dst/kitchen.json" experiments/unseen/u334/layout.json
cmp "$dst/islands.json" experiments/unseen/u343/islands.json
sha256sum "$dst"/*.pt
printf '%s  %s\n' \
   63d8f0c17119714c2466ce6f9ba14bc365e22312afa83cc65152decb74b3729d "$dst/u334.pt" \
   0db82cca61769b849989fe76fdc3669fc82a22c0c050500dddbb441e471357cc "$dst/u343.pt" | sha256sum -c -
echo 'Two exact models from twelve simulated photographs'
